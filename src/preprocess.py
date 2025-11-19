"""
DEPRECATED: This script is maintained for backward compatibility only.

Please use the new modular CLI instead:
    python -m predictive_maintenance.data.preprocess --dataset FD001 --rul-cap 125

For more information, run:
    python -m predictive_maintenance.data.preprocess --help

This wrapper will process FD001 dataset with default settings to maintain
backward compatibility with existing documentation and workflows.
"""
import sys
import warnings
from pathlib import Path

# Add src to path to enable imports
sys.path.insert(0, str(Path(__file__).parent))

from predictive_maintenance.data.preprocess import PreprocessConfig, preprocess_datasets

warnings.warn(
    "This script is deprecated. Please use: "
    "python -m predictive_maintenance.data.preprocess --dataset FD001",
    DeprecationWarning,
    stacklevel=2
)

def preprocess_data() -> None:
    """
    Main function to preprocess the data using the new modular system.
    Maintains backward compatibility with FD001 defaults.
    """
    print("\n" + "="*80)
    print("DEPRECATED: Using legacy preprocess.py")
    print("Please switch to: python -m predictive_maintenance.data.preprocess")
    print("="*80 + "\n")
    
    # Create configuration with legacy defaults
    config = PreprocessConfig(
        datasets=['FD001'],
        rul_cap=125,
        output_dir=Path('data/processed'),
        remove_constant_columns=True,
        apply_scaling=False,
        data_dir=Path('data')
    )
    
    preprocess_datasets(config)
    
    # Also maintain old file locations for backward compatibility
    print("\n" + "="*80)
    print("BACKWARD COMPATIBILITY: Creating legacy file paths")
    print("="*80 + "\n")
    
    import shutil
    old_output_dir = Path('data/processed')
    new_output_dir = old_output_dir / 'FD001'
    
    # Copy files to old locations if they don't exist or are outdated
    if (new_output_dir / 'train.csv').exists():
        shutil.copy2(new_output_dir / 'train.csv', old_output_dir / 'train_processed.csv')
        print(f"✓ Copied to {old_output_dir / 'train_processed.csv'}")
    
    if (new_output_dir / 'test.csv').exists():
        shutil.copy2(new_output_dir / 'test.csv', old_output_dir / 'test_processed.csv')
        print(f"✓ Copied to {old_output_dir / 'test_processed.csv'}")
    
    print("\nLegacy files created for backward compatibility.")
    print("Consider migrating to the new structure for better organization.\n")


if __name__ == "__main__":
    preprocess_data()
