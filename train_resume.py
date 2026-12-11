"""
Main Training Script for Plant Health Detection System (With Resume Capability)
Orchestrates the complete training pipeline with support for resuming training
"""

import os
import sys
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from datetime import datetime
import glob

# Import custom modules
import config
from data_loader import load_and_validate_datasets
from preprocessing import create_data_generators_from_directory, get_augmentation_summary
from model import build_model, display_model_architecture
from utils import save_model, plot_training_history


def set_random_seeds(seed=42):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def create_callbacks(initial_epoch=0):
    """
    Create training callbacks
    
    Returns:
        list: List of Keras callbacks
    """
    callbacks = []
    
    # Model checkpoint - save best model
    checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=config.MODEL_SAVE_PATH,
        monitor=config.CHECKPOINT_MONITOR,
        mode=config.CHECKPOINT_MODE,
        save_best_only=True,
        verbose=1
    )
    callbacks.append(checkpoint_callback)
    
    # Early stopping
    early_stopping_callback = keras.callbacks.EarlyStopping(
        monitor=config.EARLY_STOPPING_MONITOR,
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1
    )
    callbacks.append(early_stopping_callback)
    
    # Reduce learning rate on plateau
    reduce_lr_callback = keras.callbacks.ReduceLROnPlateau(
        monitor=config.EARLY_STOPPING_MONITOR,
        factor=config.REDUCE_LR_FACTOR,
        patience=config.REDUCE_LR_PATIENCE,
        min_lr=config.REDUCE_LR_MIN_LR,
        verbose=1
    )
    callbacks.append(reduce_lr_callback)
    
    # CSV Logger (append if resuming)
    csv_logger_callback = keras.callbacks.CSVLogger(
        filename=config.TRAINING_HISTORY_PATH,
        separator=',',
        append=(initial_epoch > 0)
    )
    callbacks.append(csv_logger_callback)
    
    # TensorBoard (optional)
    tensorboard_dir = os.path.join(config.MODELS_DIR, 'tensorboard_logs')
    os.makedirs(tensorboard_dir, exist_ok=True)
    tensorboard_callback = keras.callbacks.TensorBoard(
        log_dir=tensorboard_dir,
        histogram_freq=0,
        write_graph=True
    )
    callbacks.append(tensorboard_callback)
    
    print(f"\n✅ Callbacks configured:")
    print(f"   - ModelCheckpoint: Save best model based on {config.CHECKPOINT_MONITOR}")
    print(f"   - EarlyStopping: Patience = {config.EARLY_STOPPING_PATIENCE}")
    print(f"   - ReduceLROnPlateau: Patience = {config.REDUCE_LR_PATIENCE}")
    print(f"   - CSVLogger: Log to {config.TRAINING_HISTORY_PATH} (append={initial_epoch > 0})")
    print(f"   - TensorBoard: Log to {tensorboard_dir}")
    
    return callbacks


def get_latest_epoch_from_history():
    """Determine the last trained epoch from CSV logger"""
    if not os.path.exists(config.TRAINING_HISTORY_PATH):
        return 0
    
    try:
        import pandas as pd
        df = pd.read_csv(config.TRAINING_HISTORY_PATH)
        if len(df) > 0:
            return df['epoch'].max() + 1
    except Exception:
        # Fallback if pandas fails or file is empty
        pass
    return 0


def train_model(epochs=None, batch_size=None, resume=False):
    """
    Main training function
    
    Args:
        epochs: Number of training epochs (optional, uses config if None)
        batch_size: Batch size (optional, uses config if None)
        resume: Whether to resume training from saved model
    """
    # Override config if provided
    if epochs:
        config.EPOCHS = epochs
    if batch_size:
        config.BATCH_SIZE = batch_size
    
    # Set random seeds
    set_random_seeds(config.RANDOM_SEED)
    
    print("\n" + "="*80)
    print("🌱 PLANT HEALTH DETECTION SYSTEM - TRAINING PIPELINE")
    if resume:
        print("🔄 RESUMING TRAINING from saved checkpoint")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    print("="*80)
    
    # Step 1: Load and validate datasets
    print("\n📂 STEP 1: Loading and Validating Datasets")
    print("-" * 80)
    dataset_info = load_and_validate_datasets()
    
    # Step 2: Create data generators
    print("\n🔄 STEP 2: Creating Data Generators")
    print("-" * 80)
    print(get_augmentation_summary())
    
    train_generator, val_generator = create_data_generators_from_directory(
        dataset_info['class_mapping']
    )
    
    num_classes = len(train_generator.class_indices)
    print(f"\n✅ Data generators ready with {num_classes} classes")
    
    # Step 3: Build or Load model
    print("\n🏗️  STEP 3: Model Setup")
    print("-" * 80)
    
    initial_epoch = 0
    if resume and os.path.exists(config.MODEL_SAVE_PATH):
        print(f"📥 Loading model from {config.MODEL_SAVE_PATH}...")
        try:
            model = keras.models.load_model(config.MODEL_SAVE_PATH)
            initial_epoch = get_latest_epoch_from_history()
            print(f"✅ Model loaded successfully. Resuming from epoch {initial_epoch+1}")
        except Exception as e:
            print(f"⚠️ Failed to load model: {e}")
            print("🆕 Starting training from scratch instead.")
            model = build_model(num_classes=num_classes, freeze_base=True)
    else:
        if resume:
            print(f"⚠️ Checkpoint not found at {config.MODEL_SAVE_PATH}")
            print("🆕 Starting training from scratch.")
        model = build_model(num_classes=num_classes, freeze_base=True)
    
    # Display architecture (summary)
    if '--verbose' in sys.argv or '-v' in sys.argv:
        display_model_architecture(model)
    
    # Step 4: Setup callbacks
    print("\n⚙️  STEP 4: Configuring Training Callbacks")
    print("-" * 80)
    callbacks = create_callbacks(initial_epoch=initial_epoch)
    
    # Step 5: Train model
    print("\n🚀 STEP 5: Training Model")
    print("-" * 80)
    
    remaining_epochs = config.EPOCHS - initial_epoch
    if remaining_epochs <= 0:
        print(f"✅ Training already completed for {config.EPOCHS} epochs!")
        return model, None
        
    print(f"Training for {remaining_epochs} more epochs (Total: {config.EPOCHS})")
    print(f"Batch size: {config.BATCH_SIZE}")
    print("-" * 80)
    
    history = model.fit(
        train_generator,
        initial_epoch=initial_epoch,
        epochs=config.EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Step 6: Evaluate model
    print("\n📊 STEP 6: Evaluating Model")
    print("-" * 80)
    
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    
    print(f"\n🎯 Final Training Results:")
    print(f"   Training Accuracy: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
    print(f"   Training Loss: {final_train_loss:.4f}")
    print(f"   Validation Accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")
    print(f"   Validation Loss: {final_val_loss:.4f}")
    
    # Check for overfitting
    if (final_train_acc - final_val_acc) > 0.1:
        print(f"\n⚠️  Warning: Possible overfitting detected (train-val gap: {(final_train_acc - final_val_acc)*100:.2f}%)")
    
    # Step 7: Save results
    print("\n💾 STEP 7: Saving Results")
    print("-" * 80)
    
    # Save model
    save_model(model)
    
    # Plot training history
    plot_history_path = os.path.join(config.MODELS_DIR, 'training_history.png')
    # Use full history if available (merging logic would be needed for perfect plot, 
    # but plotting current session is good enough for now)
    plot_training_history(history, save_path=plot_history_path)
    
    # Save class indices
    import json
    class_indices_path = os.path.join(config.MODELS_DIR, 'class_indices.json')
    with open(class_indices_path, 'w') as f:
        json.dump(train_generator.class_indices, f, indent=2)
    print(f"✅ Class indices saved to: {class_indices_path}")
    
    # Final summary
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n📁 Generated Files:")
    print(f"   - Model: {config.MODEL_SAVE_PATH}")
    print(f"   - Class Mapping: {config.CLASS_MAPPING_PATH}")
    print(f"   - Class Indices: {class_indices_path}")
    print(f"   - Training History: {config.TRAINING_HISTORY_PATH}")
    
    return model, history


if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train Plant Health Detection Model')
    parser.add_argument('--epochs', type=int, default=None, 
                       help=f'Number of training epochs (default: {config.EPOCHS})')
    parser.add_argument('--batch-size', type=int, default=None,
                       help=f'Batch size (default: {config.BATCH_SIZE})')
    parser.add_argument('--resume', action='store_true',
                       help='Resume training from last checkpoint')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Show detailed model architecture')
    
    args = parser.parse_args()
    
    try:
        # Train the model
        model, history = train_model(
            epochs=args.epochs, 
            batch_size=args.batch_size,
            resume=args.resume
        )
        
        print("\n✨ Training completed! Your model is ready for deployment.")
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
