# Evaluation module
from .plots import (
    plot_training_curves,
    plot_augmentation_comparison,
    plot_model_comparison_grid,
    plot_confusion_matrix,
    plot_class_level_accuracy,
    plot_finetune_vs_scratch
)
from .metrics import (
    get_predictions,
    compute_class_accuracy,
    compute_metrics_from_history,
    load_history,
    find_histories
)
from .tables import (
    create_comparison_table,
    create_augmentation_table,
    create_finetune_table
)
