"""
Dataset Download and Setup Script

Downloads the ISL dataset from Kaggle and sets up the project structure.

Usage:
    python scripts/download_dataset.py

Requirements:
    - kaggle (pip install kaggle)
    - Kaggle account and API key

Dataset: Indian Sign Language (ISL)
Source: https://www.kaggle.com/datasets/prathumarikeri/indian-sign-language-isl
Classes: 35 (1-9, A-Z)
Images: ~1200 per class, 42,700+ total
"""

import os
import sys
import zipfile
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_kaggle_installed():
    """Check if kaggle CLI is installed."""
    try:
        import kaggle
        logger.info("Kaggle package found")
        return True
    except ImportError:
        logger.error(
            "Kaggle package not installed. Install with:\n"
            "  pip install kaggle"
        )
        return False


def check_kaggle_credentials():
    """Check if Kaggle API credentials are configured."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if not kaggle_json.exists():
        logger.error(
            "Kaggle credentials not found. Please:\n"
            "1. Go to https://www.kaggle.com/settings\n"
            "2. Create API token\n"
            "3. Download kaggle.json\n"
            "4. Place it in ~/.kaggle/kaggle.json\n"
            "5. Set permissions: chmod 600 ~/.kaggle/kaggle.json"
        )
        return False
    
    return True


def download_dataset():
    """Download ISL dataset from Kaggle."""
    logger.info("Downloading ISL dataset from Kaggle...")
    logger.info("Dataset: prathumarikeri/indian-sign-language-isl")
    
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        
        api = KaggleApi()
        api.authenticate()
        
        # Download dataset
        dataset_path = Path("data/isl_dataset")
        dataset_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Downloading to: {dataset_path}")
        api.dataset_download_files(
            dataset="prathumarikeri/indian-sign-language-isl",
            path=str(dataset_path),
            force=True,
            quiet=False
        )
        
        logger.info("Download complete!")
        return dataset_path
        
    except Exception as e:
        logger.error(f"Download failed: {e}")
        return None


def extract_dataset(zip_path: Path, extract_to: Path):
    """Extract downloaded zip file."""
    logger.info(f"Extracting {zip_path}...")
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        
        logger.info(f"Extracted to: {extract_to}")
        return True
        
    except Exception as e:
        logger.error(f"Extraction failed: {e}")
        return False


def setup_project_structure(dataset_path: Path):
    """Set up project directory structure."""
    logger.info("Setting up project structure...")
    
    # Create target directory
    target_dir = Path("images/data")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # Find extracted dataset
    # The dataset may be in a subdirectory
    possible_paths = [
        dataset_path / "Indian",
        dataset_path,
    ]
    
    source_dir = None
    for path in possible_paths:
        if path.exists():
            # Check if this directory contains class folders
            class_folders = [d for d in path.iterdir() if d.is_dir() and len(d.name) == 1]
            if len(class_folders) >= 26:  # At least A-Z
                source_dir = path
                break
    
    if source_dir is None:
        logger.error("Could not find dataset class folders")
        return False
    
    logger.info(f"Found dataset at: {source_dir}")
    
    # Copy class folders to project structure
    import shutil
    
    class_count = 0
    for class_dir in sorted(source_dir.iterdir()):
        if class_dir.is_dir() and len(class_dir.name) == 1:
            target_class_dir = target_dir / class_dir.name
            
            # Remove existing directory if present
            if target_class_dir.exists():
                shutil.rmtree(target_class_dir)
            
            # Copy directory
            shutil.copytree(class_dir, target_class_dir)
            
            # Count images
            image_count = len(list(target_class_dir.glob("*.jpg"))) + len(list(target_class_dir.glob("*.png")))
            logger.info(f"  {class_dir.name}: {image_count} images")
            class_count += 1
    
    logger.info(f"\nSet up {class_count} classes in {target_dir}")
    return True


def verify_dataset():
    """Verify the dataset is correctly set up."""
    logger.info("\nVerifying dataset...")
    
    data_dir = Path("images/data")
    if not data_dir.exists():
        logger.error(f"Dataset directory not found: {data_dir}")
        return False
    
    # Expected classes
    expected_classes = ['1','2','3','4','5','6','7','8','9'] + list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    
    # Check each class
    missing_classes = []
    total_images = 0
    
    for class_name in expected_classes:
        class_dir = data_dir / class_name
        if not class_dir.exists():
            missing_classes.append(class_name)
        else:
            image_count = len(list(class_dir.glob("*.jpg"))) + len(list(class_dir.glob("*.png")))
            total_images += image_count
    
    if missing_classes:
        logger.warning(f"Missing classes: {missing_classes}")
        return False
    
    logger.info(f"All {len(expected_classes)} classes present")
    logger.info(f"Total images: {total_images}")
    return True


def main():
    """Main setup function."""
    logger.info("=" * 60)
    logger.info("ISL Dataset Setup")
    logger.info("=" * 60)
    
    # Check prerequisites
    if not check_kaggle_installed():
        return
    
    if not check_kaggle_credentials():
        return
    
    # Download dataset
    dataset_path = download_dataset()
    if dataset_path is None:
        return
    
    # Find and extract zip file
    zip_files = list(dataset_path.glob("*.zip"))
    if not zip_files:
        logger.error("No zip file found in download")
        return
    
    zip_file = zip_files[0]
    extract_to = dataset_path / "extracted"
    extract_to.mkdir(exist_ok=True)
    
    if not extract_dataset(zip_file, extract_to):
        return
    
    # Set up project structure
    if not setup_project_structure(extract_to):
        return
    
    # Verify
    if verify_dataset():
        logger.info("\n" + "=" * 60)
        logger.info("Dataset setup complete!")
        logger.info("=" * 60)
        logger.info("\nNext steps:")
        logger.info("1. Generate keypoints: python dataset_keypoint_generation.py")
        logger.info("2. Train model: python train_model.py")
        logger.info("3. Evaluate: python evaluate_model.py")
    else:
        logger.error("\nDataset setup failed")


if __name__ == "__main__":
    main()
