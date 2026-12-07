#!/usr/bin/env python3
"""
Tile whole slide images (WSI) into patches for analysis.

Usage:
  python tile_wsi.py --wsi-dir data/wsi --out-dir data/tiles --tile-size 512 --step 256 --level 0 --stain-norm
"""

import argparse
import inspect
import os
import json
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # Disable decompression bomb check for large WSI files
import cv2
from skimage import filters, morphology
from skimage.color import rgb2gray
import yaml

# Try to import openslide
try:
    import openslide
    OPENSLIDE_AVAILABLE = True
except ImportError:
    OPENSLIDE_AVAILABLE = False
    logging.warning("OpenSlide not available. Some WSI formats may not be supported.")

# Try to import stain normalization
try:
    import staintools
    STAINTOOLS_AVAILABLE = True
except ImportError:
    STAINTOOLS_AVAILABLE = False
    logging.warning("Staintools not available. Stain normalization will be disabled.")

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def load_config(config_path):
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logging.error(f"Error loading config: {e}")
        return {}

class WSITiler:
    def __init__(self, tile_size=512, step=256, level=0, tissue_threshold=0.1, 
                 stain_normalization=False, tile_format='png'):
        self.tile_size = tile_size
        self.step = step
        self.level = level
        self.tissue_threshold = tissue_threshold
        self.stain_normalization = stain_normalization
        self.tile_format = tile_format
        self.logger = logging.getLogger(__name__)
        
        # Initialize stain normalizer if available and requested
        self.stain_normalizer = None
        self.stain_ref_set = False
        if stain_normalization and STAINTOOLS_AVAILABLE:
            self.setup_stain_normalizer()
    
    def setup_stain_normalizer(self):
        """Setup stain normalization with a reference image."""
        try:
            # Create or load a reference image for stain normalization
            # For now, we'll initialize it later with the first good tissue patch
            self.stain_normalizer = staintools.StainNormalizer(method='macenko')
            self.logger.info("Stain normalizer initialized")
        except Exception as e:
            self.logger.warning(f"Could not setup stain normalizer: {e}")
            self.stain_normalizer = None
    
    def open_slide(self, slide_path):
        """Open a slide file."""
        if not os.path.exists(slide_path):
            self.logger.error(f"Slide file not found: {slide_path}")
            return None
        
        try:
            if OPENSLIDE_AVAILABLE:
                # Try OpenSlide first for .svs, .tiff, etc., falling back to PIL for standard image formats
                try:
                    slide = openslide.OpenSlide(slide_path)
                    self.logger.info(f"Opened slide with OpenSlide: {slide_path}")
                    return slide
                except openslide.OpenSlideUnsupportedFormatError:
                    slide = Image.open(slide_path)
                    self.logger.info(f"Opened slide with PIL: {slide_path}")
                    return slide
            else:
                # Fallback to PIL for basic image formats
                slide = Image.open(slide_path)
                self.logger.info(f"Opened slide with PIL: {slide_path}")
                return slide
                
        except Exception as e:
            self.logger.error(f"Could not open slide {slide_path}: {e}")
            return None
    
    def get_slide_dimensions(self, slide):
        """Get slide dimensions at specified level."""
        try:
            if hasattr(slide, 'level_dimensions'):
                # OpenSlide object
                if self.level < len(slide.level_dimensions):
                    return slide.level_dimensions[self.level]
                else:
                    self.logger.warning(f"Level {self.level} not available, using level 0")
                    return slide.level_dimensions[0]
            else:
                # PIL Image object
                return slide.size
        except Exception as e:
            self.logger.error(f"Could not get slide dimensions: {e}")
            return None
    
    def extract_tissue_mask(self, slide):
        """Extract tissue mask from slide thumbnail."""
        try:
            # Get a thumbnail for tissue detection
            if hasattr(slide, 'get_thumbnail'):
                # OpenSlide
                thumbnail = slide.get_thumbnail((1024, 1024))
            else:
                # PIL Image
                thumbnail = slide.copy()
                thumbnail.thumbnail((1024, 1024), Image.LANCZOS)
            
            # Convert to numpy array
            thumbnail_array = np.array(thumbnail)
            
            if len(thumbnail_array.shape) == 3:
                # Convert to grayscale
                gray = rgb2gray(thumbnail_array)
            else:
                gray = thumbnail_array
            
            # Otsu thresholding to separate tissue from background
            threshold = filters.threshold_otsu(gray)
            tissue_mask = gray < threshold
            
            # Clean up mask with non-deprecated morphological operations
            tissue_mask = morphology.closing(tissue_mask, morphology.disk(5))
            rm_params = inspect.signature(morphology.remove_small_objects).parameters
            if "max_size" in rm_params:
                tissue_mask = morphology.remove_small_objects(tissue_mask, max_size=499)
            else:
                tissue_mask = morphology.remove_small_objects(tissue_mask, min_size=500)
            
            return tissue_mask, thumbnail
            
        except Exception as e:
            self.logger.error(f"Error extracting tissue mask: {e}")
            return None, None
    
    def calculate_tissue_percentage(self, tile_array):
        """Calculate percentage of tissue in a tile."""
        try:
            if len(tile_array.shape) == 3:
                # Convert to grayscale
                gray = rgb2gray(tile_array)
            else:
                gray = tile_array
            
            # Simple tissue detection: non-white pixels
            # White background typically has values > 0.8 in normalized images
            tissue_pixels = np.sum(gray < 0.8)
            total_pixels = gray.size
            tissue_percentage = tissue_pixels / total_pixels
            
            return tissue_percentage
            
        except Exception as e:
            self.logger.warning(f"Error calculating tissue percentage: {e}")
            return 0.0
    
    def calculate_blur_score(self, tile_array):
        """Calculate blur score using variance of Laplacian."""
        try:
            if len(tile_array.shape) == 3:
                gray = cv2.cvtColor(tile_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = tile_array
            
            # Calculate variance of Laplacian
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            return laplacian_var
            
        except Exception as e:
            self.logger.warning(f"Error calculating blur score: {e}")
            return 0.0
    
    def normalize_stain(self, tile_array):
        """Apply stain normalization to tile."""
        if not self.stain_normalizer or not STAINTOOLS_AVAILABLE:
            return tile_array
        
        try:
            # Staintools expects uint8 images
            if tile_array.dtype != np.uint8:
                tile_array = (tile_array * 255).astype(np.uint8)
            
            normalized = self.stain_normalizer.transform(tile_array)
            return normalized
            
        except Exception as e:
            self.logger.warning(f"Stain normalization failed: {e}")
            return tile_array
    
    def extract_tile(self, slide, x, y, level=None):
        """Extract a single tile from the slide."""
        if level is None:
            level = self.level
        
        try:
            if hasattr(slide, 'read_region'):
                # OpenSlide object: read_region ALWAYS expects Level-0 coordinates
                if hasattr(slide, 'level_dimensions') and level >= len(slide.level_dimensions):
                    level = 0
                if level > 0 and hasattr(slide, 'level_downsamples') and level < len(slide.level_downsamples):
                    ds = slide.level_downsamples[level]
                    x0 = int(round(x * ds))
                    y0 = int(round(y * ds))
                else:
                    x0, y0 = int(x), int(y)
                tile = slide.read_region((x0, y0), level, (self.tile_size, self.tile_size))
                # Convert RGBA to RGB
                tile = tile.convert('RGB')
            else:
                # PIL Image object
                box = (x, y, x + self.tile_size, y + self.tile_size)
                tile = slide.crop(box)
                if tile.size != (self.tile_size, self.tile_size):
                    tile = tile.resize((self.tile_size, self.tile_size), Image.LANCZOS)
            
            return np.array(tile)
            
        except Exception as e:
            self.logger.warning(f"Error extracting tile at ({x}, {y}): {e}")
            return None
    
    def save_tile(self, tile_array, output_path):
        """Save tile to disk."""
        try:
            if tile_array.dtype == np.float32 or tile_array.dtype == np.float64:
                tile_array = (tile_array * 255).astype(np.uint8)
            
            tile_image = Image.fromarray(tile_array)
            tile_image.save(output_path, quality=95 if self.tile_format.lower() == 'jpg' else None)
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving tile to {output_path}: {e}")
            return False
    
    def tile_slide(self, slide_path, output_dir, slide_id=None):
        """Tile a single slide."""
        if slide_id is None:
            slide_id = Path(slide_path).stem
        
        self.logger.info(f"Tiling slide: {slide_id}")
        
        # Open slide
        slide = self.open_slide(slide_path)
        if slide is None:
            return []
        
        # Get slide dimensions
        width, height = self.get_slide_dimensions(slide)
        if not width or not height:
            slide.close() if hasattr(slide, 'close') else None
            return []
        
        self.logger.info(f"Slide dimensions: {width} x {height}")
        
        # Create output directory for this slide
        slide_output_dir = os.path.join(output_dir, slide_id)
        os.makedirs(slide_output_dir, exist_ok=True)
        
        # Extract tissue mask for filtering
        tissue_mask, thumbnail = self.extract_tissue_mask(slide)
        if tissue_mask is not None:
            mask_h, mask_w = tissue_mask.shape[:2]
            scale_x = mask_w / float(width)
            scale_y = mask_h / float(height)
        
        # Extract tiles
        tiles_metadata = []
        tiles_saved = 0
        tiles_processed = 0
        
        for y in range(0, height - self.tile_size + 1, self.step):
            for x in range(0, width - self.tile_size + 1, self.step):
                tiles_processed += 1
                
                # Skip pure background positions using tissue_mask prior to extract_tile
                if tissue_mask is not None:
                    mx1 = max(0, int(x * scale_x))
                    my1 = max(0, int(y * scale_y))
                    mx2 = min(mask_w, max(mx1 + 1, int(np.ceil((x + self.tile_size) * scale_x))))
                    my2 = min(mask_h, max(my1 + 1, int(np.ceil((y + self.tile_size) * scale_y))))
                    mask_patch = tissue_mask[my1:my2, mx1:mx2]
                    if mask_patch.size == 0 or not np.any(mask_patch):
                        continue
                
                # Extract tile
                tile_array = self.extract_tile(slide, x, y)
                if tile_array is None:
                    continue
                
                # Check tissue percentage
                tissue_percentage = self.calculate_tissue_percentage(tile_array)
                if tissue_percentage < self.tissue_threshold:
                    continue
                
                # Check blur score
                blur_score = self.calculate_blur_score(tile_array)
                blur_threshold = 100  # Adjust based on your needs
                if blur_score < blur_threshold:
                    continue
                
                # Set up stain normalizer reference ONCE across slides if needed
                if (
                    self.stain_normalization
                    and self.stain_normalizer is not None
                    and not self.stain_ref_set
                    and tissue_percentage > 0.5
                ):
                    try:
                        if tile_array.dtype != np.uint8:
                            ref_tile = (tile_array * 255).astype(np.uint8)
                        else:
                            ref_tile = tile_array
                        
                        self.stain_normalizer.fit(ref_tile)
                        self.stain_ref_set = True
                        self.logger.info("Stain normalizer reference set")
                    except Exception as e:
                        self.logger.warning(f"Could not set stain reference: {e}")
                
                # Apply stain normalization only when reference is fitted
                if self.stain_normalization and self.stain_ref_set:
                    tile_array = self.normalize_stain(tile_array)
                
                # Save tile
                tile_name = f"{slide_id}_x{x}_y{y}_l{self.level}.{self.tile_format}"
                tile_path = os.path.join(slide_output_dir, tile_name)
                
                if self.save_tile(tile_array, tile_path):
                    tiles_metadata.append({
                        'tile_name': tile_name,
                        'tile_path': tile_path,
                        'slide_id': slide_id,
                        'slide_path': slide_path,
                        'x': x,
                        'y': y,
                        'level': self.level,
                        'tissue_percentage': tissue_percentage,
                        'blur_score': blur_score
                    })
                    tiles_saved += 1
        
        # Close slide
        if hasattr(slide, 'close'):
            slide.close()
        
        self.logger.info(f"Processed {tiles_processed} positions, saved {tiles_saved} tiles")
        return tiles_metadata

def main():
    parser = argparse.ArgumentParser(description="Tile WSI images")
    parser.add_argument("--wsi-dir", required=True, help="Directory containing WSI files")
    parser.add_argument("--out-dir", required=True, help="Output directory for tiles")
    parser.add_argument("--config", help="Configuration YAML file")
    parser.add_argument("--tile-size", type=int, default=512, help="Tile size in pixels")
    parser.add_argument("--step", type=int, default=256, help="Step size for tiling")
    parser.add_argument("--level", type=int, default=0, help="Pyramidal level to extract")
    parser.add_argument("--tissue-threshold", type=float, default=0.1, 
                        help="Minimum tissue percentage to keep tile")
    parser.add_argument("--stain-norm", action="store_true", help="Apply stain normalization")
    parser.add_argument("--tile-format", default="png", choices=["png", "jpg"], 
                        help="Output tile format")
    parser.add_argument("--max-slides", type=int, help="Maximum number of slides to process (for testing)")
    
    args = parser.parse_args()
    logger = setup_logging()
    
    # Load config if provided
    config = {}
    if args.config:
        config = load_config(args.config)
        data_config = config.get('data', {})
        
        # Override with config values if not specified in command line
        if not hasattr(args, 'tile_size') or args.tile_size == 512:
            args.tile_size = data_config.get('tile_size', 512)
        if not hasattr(args, 'step') or args.step == 256:
            args.step = data_config.get('step', 256)
        if not hasattr(args, 'level') or args.level == 0:
            args.level = data_config.get('level', 0)
        if not hasattr(args, 'tissue_threshold') or args.tissue_threshold == 0.1:
            args.tissue_threshold = data_config.get('tissue_threshold', 0.1)
        if not args.stain_norm:
            args.stain_norm = data_config.get('stain_normalization', False)
        if not hasattr(args, 'tile_format') or args.tile_format == 'png':
            args.tile_format = data_config.get('tile_format', 'png')
    
    # Check if WSI directory exists
    if not os.path.exists(args.wsi_dir):
        logger.error(f"WSI directory not found: {args.wsi_dir}")
        return 1
    
    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Initialize tiler
    tiler = WSITiler(
        tile_size=args.tile_size,
        step=args.step,
        level=args.level,
        tissue_threshold=args.tissue_threshold,
        stain_normalization=args.stain_norm,
        tile_format=args.tile_format
    )
    
    # Find WSI files
    wsi_extensions = ['.svs', '.tiff', '.tif', '.ndpi', '.vms', '.vmu', '.scn']
    wsi_files = []
    
    for ext in wsi_extensions:
        wsi_files.extend(Path(args.wsi_dir).rglob(f"*{ext}"))
        wsi_files.extend(Path(args.wsi_dir).rglob(f"*{ext.upper()}"))
    
    if not wsi_files:
        logger.error(f"No WSI files found in {args.wsi_dir}")
        return 1
    
    logger.info(f"Found {len(wsi_files)} WSI files")
    
    # Limit number of slides for testing
    if args.max_slides:
        wsi_files = wsi_files[:args.max_slides]
        logger.info(f"Limited to {len(wsi_files)} slides for testing")
    
    # Process each slide
    all_tiles_metadata = []
    
    for i, wsi_file in enumerate(wsi_files, 1):
        logger.info(f"Processing slide {i}/{len(wsi_files)}: {wsi_file.name}")
        
        try:
            tiles_metadata = tiler.tile_slide(str(wsi_file), args.out_dir)
            all_tiles_metadata.extend(tiles_metadata)
            
        except Exception as e:
            logger.error(f"Error processing slide {wsi_file}: {e}")
            continue
    
    # Save metadata
    if all_tiles_metadata:
        metadata_df = pd.DataFrame(all_tiles_metadata)
        metadata_path = os.path.join(args.out_dir, "tiles_metadata.csv")
        metadata_df.to_csv(metadata_path, index=False)
        
        logger.info(f"Saved tiles metadata: {metadata_path}")
        logger.info(f"Total tiles extracted: {len(all_tiles_metadata)}")
        
        # Create summary
        summary = {
            'total_slides_processed': len(wsi_files),
            'total_tiles_extracted': len(all_tiles_metadata),
            'tiles_per_slide_avg': len(all_tiles_metadata) / len(wsi_files) if wsi_files else 0,
            'config': {
                'tile_size': args.tile_size,
                'step': args.step,
                'level': args.level,
                'tissue_threshold': args.tissue_threshold,
                'stain_normalization': args.stain_norm,
                'tile_format': args.tile_format
            }
        }
        
        summary_path = os.path.join(args.out_dir, "tiling_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Saved tiling summary: {summary_path}")
    
    else:
        logger.error("No tiles were extracted")
        return 1
    
    logger.info("Tiling completed successfully")
    return 0

if __name__ == "__main__":
    exit(main())