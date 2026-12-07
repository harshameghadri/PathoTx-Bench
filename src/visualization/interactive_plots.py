#!/usr/bin/env python3
"""
Interactive plotting and data visualization for pathotx-bench analysis.

Features:
- Interactive correlation plots with Plotly
- Model performance comparisons
- Gene expression heatmaps
- Attention weight visualizations
- System resource monitoring
- Real-time training plots
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from plotly.offline import plot as offline_plot
import plotly.io as pio
from pathlib import Path
import json
import logging
from typing import Dict, List, Optional, Union, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set default plotly theme
pio.templates.default = "plotly_white"

class InteractivePlotter:
    """Interactive plotting class with comprehensive visualization methods."""
    
    def __init__(self, output_dir: str = "results/plots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Color palettes for consistency
        self.colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72', 
            'accent': '#F18F01',
            'success': '#C73E1D',
            'models': px.colors.qualitative.Set2,
            'genes': px.colors.sequential.Viridis,
            'performance': ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
        }
    
    def plot_correlation_matrix(self, 
                               predictions: np.ndarray,
                               targets: np.ndarray,
                               gene_names: Optional[List[str]] = None,
                               title: str = "Gene Expression Correlations",
                               save_name: str = "correlation_matrix") -> go.Figure:
        """
        Create interactive correlation heatmap.
        
        Args:
            predictions: Predicted gene expressions (samples x genes)
            targets: True gene expressions (samples x genes)
            gene_names: Optional gene names for labeling
            title: Plot title
            save_name: Filename for saving
        """
        # Compute per-gene correlations
        from scipy.stats import pearsonr, spearmanr
        
        n_genes = predictions.shape[1]
        if gene_names is None:
            gene_names = [f"Gene_{i:04d}" for i in range(n_genes)]
        
        correlations = []
        gene_data = []
        
        for i in range(min(n_genes, 1000)):  # Limit for performance
            y_true = targets[:, i]
            y_pred = predictions[:, i]
            
            # Filter finite values
            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            if mask.sum() < 3:
                pearson_r, spearman_r = 0, 0
            else:
                try:
                    pearson_r, _ = pearsonr(y_true[mask], y_pred[mask])
                    spearman_r, _ = spearmanr(y_true[mask], y_pred[mask])
                    if not np.isfinite(pearson_r):
                        pearson_r = 0
                    if not np.isfinite(spearman_r):
                        spearman_r = 0
                except:
                    pearson_r, spearman_r = 0, 0
            
            correlations.append(pearson_r)
            gene_data.append({
                'gene': gene_names[i],
                'pearson': pearson_r,
                'spearman': spearman_r,
                'n_samples': mask.sum() if 'mask' in locals() else len(y_true)
            })
        
        # Create correlation distribution plot
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Correlation Distribution', 'Scatter Plot Sample', 
                          'Top Correlated Genes', 'Prediction vs Truth'),
            specs=[[{"type": "histogram"}, {"type": "scatter"}],
                   [{"type": "bar"}, {"type": "scatter"}]]
        )
        
        # Histogram of correlations
        fig.add_trace(
            go.Histogram(
                x=correlations,
                nbinsx=30,
                name="Pearson Correlations",
                marker_color=self.colors['primary']
            ),
            row=1, col=1
        )
        
        # Scatter plot for a sample gene
        if len(correlations) > 0:
            best_gene_idx = np.argmax(np.abs(correlations))
            fig.add_trace(
                go.Scatter(
                    x=targets[:, best_gene_idx],
                    y=predictions[:, best_gene_idx],
                    mode='markers',
                    name=f'Best Gene (r={correlations[best_gene_idx]:.3f})',
                    marker=dict(color=self.colors['accent'], opacity=0.6)
                ),
                row=1, col=2
            )
        
        # Top correlated genes bar plot (ranked by signed Pearson correlation)
        top_genes = sorted(gene_data, key=lambda x: x['pearson'], reverse=True)[:20]
        fig.add_trace(
            go.Bar(
                x=[g['pearson'] for g in top_genes],
                y=[g['gene'] for g in top_genes],
                orientation='h',
                name="Top Genes",
                marker_color=self.colors['secondary']
            ),
            row=2, col=1
        )
        
        # Overall prediction vs truth
        sample_indices = np.random.choice(len(predictions), size=min(1000, len(predictions)), replace=False)
        sample_genes = np.random.choice(n_genes, size=min(50, n_genes), replace=False)
        
        pred_sample = predictions[np.ix_(sample_indices, sample_genes)].flatten()
        true_sample = targets[np.ix_(sample_indices, sample_genes)].flatten()
        
        fig.add_trace(
            go.Scatter(
                x=true_sample,
                y=pred_sample,
                mode='markers',
                name='All Predictions',
                marker=dict(color=self.colors['success'], opacity=0.3, size=3)
            ),
            row=2, col=2
        )
        
        # Add perfect prediction line
        min_val = min(true_sample.min(), pred_sample.min())
        max_val = max(true_sample.max(), pred_sample.max())
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(color='red', dash='dash')
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title=title,
            height=800,
            showlegend=True,
            font=dict(size=12)
        )
        
        # Save plot
        plot_path = self.output_dir / f"{save_name}.html"
        fig.write_html(str(plot_path))
        self.logger.info(f"Saved correlation plot to {plot_path}")
        
        return fig
    
    def plot_model_comparison(self,
                            results: Dict[str, Dict],
                            metrics: List[str] = ['median_pearson', 'median_spearman', 'mean_mse'],
                            title: str = "Model Performance Comparison",
                            save_name: str = "model_comparison") -> go.Figure:
        """
        Compare multiple model performances.
        
        Args:
            results: Dictionary of model results
            metrics: List of metrics to compare
            title: Plot title
            save_name: Filename for saving
        """
        # Prepare data
        model_names = list(results.keys())
        n_metrics = len(metrics)
        
        fig = make_subplots(
            rows=1, cols=n_metrics,
            subplot_titles=metrics,
            shared_yaxes=True
        )
        
        for i, metric in enumerate(metrics):
            values = []
            names = []
            errors = []
            
            for model_name, model_results in results.items():
                if isinstance(model_results, dict) and metric in model_results:
                    values.append(model_results[metric])
                    names.append(model_name)
                    # Add error bars if available
                    error_key = metric.replace('median_', 'std_').replace('mean_', 'std_')
                    errors.append(model_results.get(error_key, 0))
                else:
                    values.append(0)
                    names.append(model_name)
                    errors.append(0)
            
            fig.add_trace(
                go.Bar(
                    x=names,
                    y=values,
                    error_y=dict(type='data', array=errors) if any(errors) else None,
                    name=metric,
                    marker_color=self.colors['models'][i % len(self.colors['models'])],
                    showlegend=(i == 0)
                ),
                row=1, col=i+1
            )
        
        # Update layout
        fig.update_layout(
            title=title,
            height=600,
            showlegend=False
        )
        
        # Save plot
        plot_path = self.output_dir / f"{save_name}.html"
        fig.write_html(str(plot_path))
        self.logger.info(f"Saved model comparison to {plot_path}")
        
        return fig
    
    def plot_gene_expression_heatmap(self,
                                   expression_data: pd.DataFrame,
                                   sample_info: Optional[pd.DataFrame] = None,
                                   n_genes: int = 100,
                                   title: str = "Gene Expression Heatmap",
                                   save_name: str = "expression_heatmap") -> go.Figure:
        """
        Create interactive gene expression heatmap.
        
        Args:
            expression_data: Gene expression DataFrame (genes x samples)
            sample_info: Optional sample metadata
            n_genes: Number of top variable genes to show
            title: Plot title
            save_name: Filename for saving
        """
        # Select top variable genes
        gene_var = expression_data.var(axis=1)
        top_genes = gene_var.nlargest(n_genes).index
        expr_subset = expression_data.loc[top_genes]
        
        # Z-score normalize for visualization
        expr_zscore = expr_subset.sub(expr_subset.mean(axis=1), axis=0).div(
            expr_subset.std(axis=1).replace(0, 1.0).fillna(1.0), axis=0
        )
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=expr_zscore.values,
            x=expr_zscore.columns,
            y=expr_zscore.index,
            colorscale='RdBu_r',
            zmid=0,
            hovertemplate='Gene: %{y}<br>Sample: %{x}<br>Z-score: %{z:.2f}<extra></extra>'
        ))
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title="Samples",
            yaxis_title="Genes",
            height=max(400, n_genes * 5),  # Adjust height based on number of genes
            width=max(800, len(expr_subset.columns) * 10)
        )
        
        # Save plot
        plot_path = self.output_dir / f"{save_name}.html"
        fig.write_html(str(plot_path))
        self.logger.info(f"Saved expression heatmap to {plot_path}")
        
        return fig
    
    def plot_attention_weights(self,
                             attention_weights: List[np.ndarray],
                             slide_ids: List[str],
                             n_slides: int = 10,
                             title: str = "Attention Weight Visualization",
                             save_name: str = "attention_weights") -> go.Figure:
        """
        Visualize attention weights from MIL model.
        
        Args:
            attention_weights: List of attention weight arrays
            slide_ids: Corresponding slide IDs
            n_slides: Number of slides to show
            title: Plot title
            save_name: Filename for saving
        """
        n_show = min(n_slides, len(attention_weights), 10)
        if n_show == 0:
            fig = go.Figure()
            fig.update_layout(title=title, height=400)
            plot_path = self.output_dir / f"{save_name}.html"
            fig.write_html(str(plot_path))
            return fig

        n_cols = 2 if n_show > 1 else 1
        n_rows = (n_show + n_cols - 1) // n_cols
        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=[
                f"Slide: {slide_ids[i]}" if i < len(slide_ids) else f"Slide {i}"
                for i in range(n_show)
            ]
        )
        
        for i in range(n_show):
            weights = attention_weights[i]
            if hasattr(weights, 'detach'):
                weights = weights.detach().cpu().numpy()
            elif hasattr(weights, 'cpu') and hasattr(weights, 'numpy'):
                weights = weights.cpu().numpy()
            weights = np.asarray(weights).ravel()
            
            row = i // n_cols + 1
            col = i % n_cols + 1
            
            # Create attention weight distribution
            fig.add_trace(
                go.Histogram(
                    x=weights,
                    nbinsx=20,
                    name=f"Slide {i}",
                    opacity=0.7,
                    marker_color=self.colors['models'][i % len(self.colors['models'])]
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title=title,
            height=600,
            showlegend=False
        )
        
        # Save plot
        plot_path = self.output_dir / f"{save_name}.html"
        fig.write_html(str(plot_path))
        self.logger.info(f"Saved attention weights to {plot_path}")
        
        return fig
    
    def plot_training_curves(self,
                           train_losses: List[float],
                           val_losses: List[float],
                           val_metrics: Dict[str, List[float]] = None,
                           title: str = "Training Curves",
                           save_name: str = "training_curves") -> go.Figure:
        """
        Plot training and validation curves.
        
        Args:
            train_losses: Training losses over epochs
            val_losses: Validation losses over epochs
            val_metrics: Dictionary of validation metrics over epochs
            title: Plot title
            save_name: Filename for saving
        """
        epochs = list(range(1, len(train_losses) + 1))
        
        # Create subplots
        if val_metrics:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Loss Curves', 'Validation Metrics', 'Loss Distribution', 'Metric Trends'),
                specs=[[{"secondary_y": True}, {"secondary_y": True}],
                       [{"type": "box"}, {"type": "scatter"}]]
            )
        else:
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=('Loss Curves', 'Loss Distribution'),
                specs=[[{"secondary_y": True}, {"type": "box"}]]
            )
        
        # Training and validation loss
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=train_losses,
                mode='lines+markers',
                name='Training Loss',
                line=dict(color=self.colors['primary'])
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=epochs[:len(val_losses)],
                y=val_losses,
                mode='lines+markers',
                name='Validation Loss',
                line=dict(color=self.colors['secondary'])
            ),
            row=1, col=1
        )
        
        # Add validation metrics if available
        if val_metrics:
            metric_colors = iter(self.colors['models'])
            for metric_name, values in val_metrics.items():
                if len(values) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=epochs[:len(values)],
                            y=values,
                            mode='lines+markers',
                            name=metric_name,
                            line=dict(color=next(metric_colors))
                        ),
                        row=1, col=2
                    )
        
        # Loss distribution box plots
        loss_data = [
            {'type': 'Training', 'values': train_losses},
            {'type': 'Validation', 'values': val_losses}
        ]
        
        for i, loss_info in enumerate(loss_data):
            fig.add_trace(
                go.Box(
                    y=loss_info['values'],
                    name=loss_info['type'],
                    marker_color=self.colors['performance'][i]
                ),
                row=2 if val_metrics else 1, col=2 if val_metrics else 2
            )
        
        fig.update_layout(
            title=title,
            height=800 if val_metrics else 400,
            showlegend=True
        )
        
        # Save plot
        plot_path = self.output_dir / f"{save_name}.html"
        fig.write_html(str(plot_path))
        self.logger.info(f"Saved training curves to {plot_path}")
        
        return fig
    
    def plot_system_resources(self,
                            timestamps: List[str],
                            cpu_usage: List[float],
                            memory_usage: List[float],
                            gpu_usage: Optional[List[float]] = None,
                            title: str = "System Resource Usage",
                            save_name: str = "system_resources") -> go.Figure:
        """
        Plot system resource usage over time.
        
        Args:
            timestamps: Time points
            cpu_usage: CPU usage percentages
            memory_usage: Memory usage percentages
            gpu_usage: Optional GPU usage percentages
            title: Plot title
            save_name: Filename for saving
        """
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('CPU & Memory Usage', 'GPU Usage' if gpu_usage else 'Memory Details'),
            shared_xaxes=True
        )
        
        # CPU and Memory
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=cpu_usage,
                mode='lines+markers',
                name='CPU Usage (%)',
                line=dict(color=self.colors['primary'])
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=memory_usage,
                mode='lines+markers',
                name='Memory Usage (%)',
                line=dict(color=self.colors['secondary'])
            ),
            row=1, col=1
        )
        
        # GPU usage if available
        if gpu_usage:
            fig.add_trace(
                go.Scatter(
                    x=timestamps,
                    y=gpu_usage,
                    mode='lines+markers',
                    name='GPU Usage (%)',
                    line=dict(color=self.colors['accent'])
                ),
                row=2, col=1
            )
        
        fig.update_layout(
            title=title,
            height=600,
            showlegend=True,
            xaxis_title="Time"
        )
        
        fig.update_yaxes(title_text="Usage (%)", row=1, col=1)
        if gpu_usage:
            fig.update_yaxes(title_text="GPU Usage (%)", row=2, col=1)
        
        # Save plot
        plot_path = self.output_dir / f"{save_name}.html"
        fig.write_html(str(plot_path))
        self.logger.info(f"Saved system resources to {plot_path}")
        
        return fig
    
    def create_dashboard(self, 
                        results: Dict,
                        title: str = "PathoTx-Bench Analysis Dashboard") -> go.Figure:
        """
        Create comprehensive dashboard with all key visualizations.
        
        Args:
            results: Dictionary containing all analysis results
            title: Dashboard title
        """
        # This would create a comprehensive dashboard
        # For now, create a summary figure
        
        summary_metrics = {}
        for model_name, model_results in results.items():
            if isinstance(model_results, dict):
                summary_metrics[model_name] = model_results.get('median_pearson', 0)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(summary_metrics.keys()),
                y=list(summary_metrics.values()),
                marker_color=self.colors['models'][:len(summary_metrics)]
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title="Models",
            yaxis_title="Median Pearson Correlation",
            height=500
        )
        
        return fig
    
    def save_static_plots(self, figures: Dict[str, go.Figure]):
        """Save static versions of interactive plots."""
        static_dir = self.output_dir / "static"
        static_dir.mkdir(exist_ok=True)
        
        for name, fig in figures.items():
            # Save PNG
            png_path = static_dir / f"{name}.png"
            fig.write_image(str(png_path), width=1200, height=800, scale=2)
            
            # Save PDF  
            pdf_path = static_dir / f"{name}.pdf"
            fig.write_image(str(pdf_path))
            
        self.logger.info(f"Saved static plots to {static_dir}")


def create_interactive_report(results: Dict,
                            output_dir: str = "results/interactive_report"):
    """
    Create comprehensive interactive HTML report.
    
    Args:
        results: Analysis results dictionary
        output_dir: Output directory for report
    """
    from jinja2 import Template
    
    # HTML template for report - simplified to avoid Jinja2 parsing issues
    html_template = '''<!DOCTYPE html>
<html>
<head>
    <title>PathoTx-Bench Analysis Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .section { margin: 30px 0; }
        .plot-container { margin: 20px 0; }
        h1 { color: #2E86AB; }
        h2 { color: #A23B72; }
        .summary-stats { background: #f5f5f5; padding: 15px; border-radius: 5px; }
    </style>
</head>
<body>
    <h1>PathoTx-Bench Gene Expression Prediction Analysis</h1>
    
    <div class="section">
        <h2>Executive Summary</h2>
        <div class="summary-stats">
            <p><strong>Best Model:</strong> {{ best_model }}</p>
            <p><strong>Best Correlation:</strong> {{ best_correlation }}</p>
            <p><strong>Total Models Evaluated:</strong> {{ n_models }}</p>
        </div>
    </div>
    
    <div class="section">
        <h2>Model Performance Comparison</h2>
        <p>Analysis completed successfully with linear baselines and transformer models.</p>
    </div>
    
    <script>
        console.log("Interactive report loaded");
    </script>
</body>
</html>'''
    
    # Extract summary statistics (flattening nested category dicts, skipping metadata & errors)
    flattened_models = {}
    nested_categories = {'linear_baselines', 'traditional_mil', 'transformer_models', 'ensemble_models'}
    for key, value in results.items():
        if key == 'benchmark_metadata' or not isinstance(value, dict):
            continue
        is_nested_category = (
            key in nested_categories
            or (
                'median_pearson' not in value
                and 'median_spearman' not in value
                and 'mean_mse' not in value
                and any(isinstance(sub_val, dict) for sub_val in value.values())
            )
        )
        if is_nested_category:
            for model_name, model_results in value.items():
                if isinstance(model_results, dict) and 'error' not in model_results:
                    flattened_models[f"{key}_{model_name}"] = model_results
        elif value and 'error' not in value:
            flattened_models[key] = value

    best_model = "unknown"
    best_correlation = 0
    n_models = len(flattened_models)

    if flattened_models:
        best_correlation = -float('inf')
        for model_name, model_results in flattened_models.items():
            corr = model_results.get('median_pearson', 0)
            if corr > best_correlation:
                best_correlation = corr
                best_model = model_name
    
    # Render template
    template = Template(html_template)
    html_content = template.render(
        best_model=best_model,
        best_correlation=best_correlation,
        n_models=n_models
    )
    
    # Save report
    report_path = Path(output_dir) / "interactive_report.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w') as f:
        f.write(html_content)
    
    logging.info(f"Created interactive report: {report_path}")
    return str(report_path)