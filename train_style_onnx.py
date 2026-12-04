"""Fast style model training using ONNX encoders for feature extraction."""

import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import cv2
import joblib
import numpy as np
import onnxruntime as ort
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error

# Set up path - ONLY backend, NOT release (release doesn't have v4 module)
sys.path.insert(0, "/Volumes/Work/CULL&EDIT/backend")

# Import through backend (this works)
from backend.app.training.develop_params import TARGET_NAMES
from backend.app.training.regressor_numpy import HeteroscedasticRidge
from backend.editor.features.assembler import TabularExtractor
from backend.editor.config import FeatureConfig

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
log = logging.getLogger("train_style_onnx")

# Constants
JOBS_DIR = Path("/Volumes/Work/CULL&EDIT/data/jobs")
OUTPUT_DIR = Path("/Volumes/Work/CULL&EDIT/models/style_v3")
PCA_DIR = OUTPUT_DIR / "pca_artifacts"

EXPECTED_VISUAL_DIM = 1920  # DINOv2 768 + SigLIP2 1152
PCA_COMPONENTS = 100
PCA_WHITEN = True
PCA_RANDOM_STATE = 42

TECHNICAL_LOCKED_PARAMS = {
    "temp_delta", "tint_delta", "exposure", "highlights", "shadows", "whites", "blacks"
}


class ONNXVisualExtractor:
    """Fast visual feature extractor using ONNX models."""
    
    def __init__(self, device: str = "cpu"):
        providers = ['CPUExecutionProvider'] if device == "cpu" else ['CoreMLExecutionProvider', 'CPUExecutionProvider']
        
        log.info("Loading DINOv2 ONNX model...")
        self.dinov2_sess = ort.InferenceSession(
            '/Volumes/Work/CULL&EDIT/models/encoders/dinov2_vitb14.onnx', 
            providers=providers
        )
        
        log.info("Loading SigLIP2 ONNX model...")
        self.siglip2_sess = ort.InferenceSession(
            '/Volumes/Work/CULL&EDIT/models/encoders/siglip2_so400m.onnx', 
            providers=providers
        )
        
        self.visual_dim = EXPECTED_VISUAL_DIM
        
        # Warm up
        dummy = np.zeros((1, 3, 518, 518), dtype=np.float32)
        self.dinov2_sess.run(None, {'image': dummy})
        dummy2 = np.zeros((1, 3, 384, 384), dtype=np.float32)
        self.siglip2_sess.run(None, {'image': dummy2})
        log.info("ONNX models warmed up")
    
    def extract(self, rgb: np.ndarray) -> np.ndarray:
        """Extract DINOv2 + SigLIP2 features (1920 dim)."""
        # DINOv2: 518x518
        dinov2_img = cv2.resize(rgb, (518, 518)).astype(np.float32) / 255.0
        dinov2_img = np.transpose(dinov2_img, (2, 0, 1))[None]
        dinov2_feat = self.dinov2_sess.run(None, {'image': dinov2_img})[0]
        
        # SigLIP2: 384x384
        siglip2_img = cv2.resize(rgb, (384, 384)).astype(np.float32) / 255.0
        siglip2_img = np.transpose(siglip2_img, (2, 0, 1))[None]
        siglip2_feat = self.siglip2_sess.run(None, {'image': siglip2_img})[0]
        
        # Concatenate
        visual = np.concatenate([dinov2_feat, siglip2_feat], axis=1).astype(np.float32)
        return visual[0]


class CombinedFeatureExtractor:
    """Combines ONNX visual features with TabularExtractor tabular features."""
    
    def __init__(self, device: str = "cpu"):
        self.visual_extractor = ONNXVisualExtractor(device)
        
        # Tabular extractor (uses V4 + extras internally)
        feat_cfg = FeatureConfig(
            use_metadata=True,
            use_handcrafted=True,
            hist_bins=12,
            include_lens=True,
        )
        self.tabular_extractor = TabularExtractor(feat_cfg, None, None)
        
        self.visual_dim = self.visual_extractor.visual_dim
        self.tabular_dim = self.tabular_extractor.dim
        self.total_dim = self.visual_dim + self.tabular_dim
        log.info(f"Feature dimensions: visual={self.visual_dim}, tabular={self.tabular_dim}, total={self.total_dim}")
    
    def extract(self, rgb: np.ndarray, meta: dict = None) -> np.ndarray:
        """Extract all features: visual + tabular."""
        visual = self.visual_extractor.extract(rgb)
        tabular, _ = self.tabular_extractor.extract(rgb, meta)
        return np.concatenate([visual, tabular]).astype(np.float32)


def load_training_data(jobs_dir: Path, max_images: int = None) -> Tuple[List[np.ndarray], List[np.ndarray], List[Path]]:
    """
    Load images and their develop parameters from job JSON files.
    Returns: (images, targets, paths)
    """
    log.info(f"Scanning {jobs_dir} for job JSON files...")
    
    # Find all job JSON files (not debug reports)
    json_files = list(jobs_dir.glob("*.json"))
    json_files = [f for f in json_files if not f.name.endswith("_debug_report.json")]
    log.info(f"Found {len(json_files)} job JSON files")
    
    images = []
    targets = []
    paths = []
    count = 0
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                job_data = json.load(f)
        except Exception as e:
            log.warning(f"Failed to load {json_file}: {e}")
            continue
        
        job_id = json_file.stem
        previews_dir = jobs_dir / job_id / "previews"
        
        if not previews_dir.exists():
            continue
        
        frames = job_data.get('frames', [])
        
        for frame in frames:
            if max_images and count >= max_images:
                break
            
            basename = frame.get('basename')
            if not basename:
                continue
            
            # Find preview image
            preview_path = previews_dir / f"{basename}.jpg"
            if not preview_path.exists():
                # Try other extensions
                for ext in ['.JPG', '.jpeg', '.JPEG']:
                    alt_path = previews_dir / f"{basename}{ext}"
                    if alt_path.exists():
                        preview_path = alt_path
                        break
                else:
                    continue
            
            # Load image
            try:
                img = cv2.imread(str(preview_path))
                if img is None:
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                rgb = rgb.astype(np.float32) / 255.0
            except Exception as e:
                log.warning(f"Failed to load {preview_path}: {e}")
                continue
            
            # Extract develop parameters
            develop = frame.get('develop', {})
            if not develop:
                continue
            
            # Build target vector in TARGET_NAMES order
            target = []
            for param in TARGET_NAMES:
                val = develop.get(param, 0.0)
                target.append(float(val))
            
            target = np.array(target, dtype=np.float32)
            
            images.append(rgb)
            targets.append(target)
            paths.append(preview_path)
            count += 1
        
        if max_images and count >= max_images:
            break
    
    log.info(f"Loaded {len(images)} images with targets")
    return images, targets, paths


def save_pca_artifacts(pca: PCA, output_dir: Path, training_samples: int, raw_feature_dim: int):
    """Save PCA artifacts to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    np.savez_compressed(
        output_dir / "pca.npz",
        components=pca.components_.astype(np.float32),
        mean=pca.mean_.astype(np.float32),
        explained_variance=pca.explained_variance_.astype(np.float32),
        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
        singular_values=pca.singular_values_.astype(np.float32),
        n_components=np.array([pca.n_components_], dtype=np.int32),
        n_features_in=np.array([pca.n_features_in_], dtype=np.int32),
    )
    
    metadata = {
        "n_components": int(pca.n_components_),
        "n_features_in": int(pca.n_features_in_),
        "whiten": PCA_WHITEN,
        "random_state": PCA_RANDOM_STATE,
        "svd_solver": "full",
        "training_samples": training_samples,
        "raw_feature_dim": raw_feature_dim,
        "pca_components": int(pca.n_components_),
        "pca_whiten": PCA_WHITEN,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "total_explained_variance": float(pca.explained_variance_ratio_.sum()),
    }
    
    with open(output_dir / "pca_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    log.info(f"Saved PCA artifacts to {output_dir}")


def main(max_images: int = None):
    log.info("="*60)
    log.info("PHASE 3B: STYLE MODEL RETRAINING FROM JOBS FOLDER (ONNX)")
    log.info("="*60)
    
    output_dir = OUTPUT_DIR
    pca_dir = PCA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    pca_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load images and targets from jobs folder
    log.info("Loading images and develop parameters from jobs folder...")
    images, targets, paths = load_training_data(JOBS_DIR, max_images=max_images)
    
    if len(images) == 0:
        log.error("No images loaded!")
        return 1
    
    log.info(f"Loaded {len(images)} images with targets")
    
    # Check target statistics
    targets_arr = np.stack(targets)
    log.info(f"Target shape: {targets_arr.shape}")
    
    # 2. Build feature extractor
    log.info("Building combined feature extractor (ONNX visual + V4 tabular)...")
    extractor = CombinedFeatureExtractor(device="cpu")
    
    # Test extraction on first image
    test_rgb = images[0]
    test_features = extractor.extract(test_rgb)
    raw_feature_dim = len(test_features)
    log.info(f"Raw feature dimension: {raw_feature_dim}")
    log.info(f"  Visual: {extractor.visual_dim}")
    log.info(f"  Tabular: {extractor.tabular_dim}")
    
    # 3. Extract raw features for all images
    log.info("Extracting raw features for all images...")
    X_raw = []
    
    for i, rgb in enumerate(images):
        if i % 100 == 0:
            log.info(f"Processing {i+1}/{len(images)}")
        
        try:
            raw_features = extractor.extract(rgb)
            X_raw.append(raw_features)
        except Exception as e:
            log.warning(f"Failed to extract features from {paths[i]}: {e}")
            X_raw.append(np.zeros(raw_feature_dim, dtype=np.float32))
    
    X_raw = np.stack(X_raw)  # (n_samples, raw_feature_dim)
    y = np.stack(targets)    # (n_samples, n_targets)
    log.info(f"Raw features shape: {X_raw.shape}")
    log.info(f"Targets shape: {y.shape}")
    
    # 4. Fit PCA on full dataset
    n_samples = X_raw.shape[0]
    n_components = min(PCA_COMPONENTS, n_samples - 1, X_raw.shape[1])
    if n_components < PCA_COMPONENTS:
        log.warning(f"Reducing PCA components from {PCA_COMPONENTS} to {n_components} due to sample size")
    
    log.info(f"Fitting PCA (n_components={n_components}, whiten={PCA_WHITEN})...")
    pca = PCA(n_components=n_components, whiten=PCA_WHITEN, random_state=PCA_RANDOM_STATE)
    X_pca = pca.fit_transform(X_raw)
    
    log.info(f"PCA fitted: {pca.n_components_} components, "
             f"explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    # Save PCA artifacts
    save_pca_artifacts(pca, pca_dir, len(images), raw_feature_dim)
    
    # Transform and standardize
    X_pca = pca.transform(X_raw)
    train_mean = X_pca.mean(axis=0)
    train_std = X_pca.std(axis=0) + 1e-8
    
    X_train = (X_pca - train_mean) / train_std
    
    # Save standardization params
    np.savez_compressed(
        output_dir / "standardization.npz",
        mean=train_mean.astype(np.float32),
        std=train_std.astype(np.float32),
    )
    
    # 5. Train Ridge
    log.info("Training HeteroscedasticRidge (l2=5.0)...")
    ridge = HeteroscedasticRidge(l2=5.0)
    ridge.fit(X_train, y)
    
    # Save model
    model_path = output_dir / "style_model.joblib"
    joblib.dump(ridge, model_path)
    log.info(f"Saved model to {model_path}")
    
    # Save in NPZ format (matching existing model structure)
    log.info("Saving model in NPZ format...")
    npz_path = output_dir / "style_ridge.npz"
    np.savez_compressed(
        npz_path,
        mu=train_mean.astype(np.float64),
        sd=train_std.astype(np.float64),
        W=ridge.W.astype(np.float64),      # Use W not coef_
        Wv=ridge.Wv.astype(np.float64),    # Use Wv not var_coef_
        l2=np.array([5.0], dtype=np.float64),
        bounds_json=np.array(json.dumps({k: [float(np.min(y[:, i])), float(np.max(y[:, i]))] 
                                         for i, k in enumerate(TARGET_NAMES)}), dtype=object),
    )
    log.info(f"Saved NPZ model to {npz_path}")
    
    # Save metadata
    with open(output_dir / "model_metadata.json", "w") as f:
        json.dump({
            "training_samples": len(images),
            "raw_feature_dim": raw_feature_dim,
            "pca_components": int(pca.n_components_),
            "pca_whiten": PCA_WHITEN,
            "model_type": "HeteroscedasticRidge",
            "output_parameters": len(TARGET_NAMES),
            "feature_pipeline_version": "dinov2_siglip2_v4_pca100_onnx",
            "artifact_version": "3.0",
            "training_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "random_seed": PCA_RANDOM_STATE,
            "locked_parameters": list(TECHNICAL_LOCKED_PARAMS),
            "style_parameters": sorted(set(TARGET_NAMES) - TECHNICAL_LOCKED_PARAMS),
            "target_names": TARGET_NAMES,
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        }, f, indent=2)
    
    # Quick validation
    log.info("Running quick validation on training set...")
    y_pred, _ = ridge.predict(X_train)
    for i, name in enumerate(TARGET_NAMES):
        mae = mean_absolute_error(y[:, i], y_pred[:, i])
        if mae > 0.01:
            log.info(f"  {name}: MAE={mae:.4f}")
    
    log.info("Training complete!")
    return 0


if __name__ == "__main__":
    max_imgs = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sys.exit(main(max_images=max_imgs))
