import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Tuple, Any

def load_data(filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load the preprocessed dataset from the .npz file
    """
    with np.load(filepath) as data:
        X = data["X"]
        Y = data["Y"]
        labels = data["labels"]
    return X, Y, labels

def train_krr_model(X_train: np.ndarray, Y_train: np.ndarray) -> Any:
    """
    Train a Kernel Ridge Regression model using GridSearchCV
    for hyperparameter optimization.

    Parameters
    ----------
    X_train : np.ndarray 
        Training features (Coulomb Matrices)
    Y_train : np.ndarray 
        Training targets  (Activation Energies)

    Returns
    -------
    best_estimator : sklearn.kernel_ridge.KernelRidge
        The optimized model
    """
    krr = KernelRidge(kernel="laplacian")
    
    param_grid = {
        "alpha": np.logspace(-9, 1, 10),
        "gamma": np.logspace(-4, 1, 10)
    }

    print("Training KRR with hyperparameter search (GridSearchCV)...")
    grid_search = GridSearchCV(krr, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_search.fit(X_train, Y_train)

    print(f"Best hyperparameters: {grid_search.best_params_}")
    return grid_search.best_estimator_

def evaluate_model(model: Any, X_test: np.ndarray, Y_test: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Predict on test set and print performance metrics.
    """
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(Y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(Y_test, y_pred))
    r2 = r2_score(Y_test, y_pred)

    print(f"\n--- Model Evaluation ---")
    print(f"R2 Score:   {r2:.4f}")
    print(f"MAE:        {mae:.4f}")
    print(f"RMSE:       {rmse:.4f}")

    return y_pred, r2

def plot_results(Y_test: np.ndarray, y_pred: np.ndarray, r2: float,
                 save_path: str = "results_parity_plot.png"):
    """
    Generate and save a parity plot (True vs Predicted).
    """
    plt.figure(figsize=(9, 8))
    sns.set_style("whitegrid")

    plt.scatter(Y_test, y_pred, alpha=0.6, c='royalblue', edgecolors='w',
                s=60, label=f"Test Data ($R^2$={r2:.4f})")
    
    min_val = min(Y_test.min(), y_pred.min())
    max_val = max(Y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect Prediction")

    plt.xlabel("True Activation Energy (LCCSD) [kcal/mol]", fontsize=12)
    plt.ylabel("Predicted Activation Energy (KRR) [kcal/mol]", fontsize=12)
    plt.title("Reaction Barrier Prediction: Coulomb Matrix + KRR\n(Laplacian Kernel)",
              fontsize=14, fontweight="bold")
    
    plt.legend(loc="upper left", fontsize=11)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    print(f"\nPlot saved to '{save_path}'")
    # plt.show()

def save_model(model: Any, filename: str):
    """
    Save the KRR model.
    """
    joblib.dump(model, filename)
    print(f"\nModel saved to '{filename}'")

if __name__ == "__main__":
    # Load data
    DATA_FILE = "dataset_XY.npz"
    try:
        X, Y, labels = load_data(DATA_FILE)
        print(f"Data loaded: {len(X)} samples.")
    except FileNotFoundError:
        print(f"Error: '{DATA_FILE}' not found. Run dataset_loader.py first.")
        exit()
    
    # Split data
    gss = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=42)
    train_idx, test_idx = next(gss.split(X, Y, labels))

    X_train = X[train_idx]
    Y_train = Y[train_idx]

    X_test = X[test_idx]
    Y_test = Y[test_idx]

    # Train
    start = time.perf_counter()
    best_model = train_krr_model(X_train, Y_train)
    end = time.perf_counter()
    print(f"\nTraining time: {end - start:.2f} seconds")

    # Evaluate
    y_pred, r2_score_val = evaluate_model(best_model, X_test, Y_test)

    # Visualize
    plot_results(Y_test, y_pred, r2_score_val)

    # Save model
    MODEL_FILENAME = "krr_model.joblib"
    save_model(best_model, MODEL_FILENAME)