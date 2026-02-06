import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple

ATOMIC_NUMBERS = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Cl": 17, "Br": 35
}
METHOD = "lccsd"
REACTANT = "rcu"

@dataclass
class ReactionSample:
    """
    Represent a single reaction data sample.
    Stores metadata, molecular geometry, and target values.
    """
    label: str
    reaction_type: str          # 'sn2' or 'e2' (lowercase)
    filename: str
    activation_energy: float
    atoms_Z: np.ndarray         # Atomic Numbers array
    coords: np.ndarray          # Coordinates (N, 3) array

def parse_xyz_file(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read an XYZ file and return its atomic numbers and coordinates.

    Parameters
    ----------
    filepath : str
        Path to the XYZ file

    Returns
    -------
    Z_array : np.ndarray
        Atomic numbers array
    R_array : np.ndarray
        Cartesian coordinates
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    with open(filepath) as xyz_file:
        lines = xyz_file.readlines()[2:] # Skip the first two lines (XYZ header)

    z_list = []
    r_list = []

    for line in lines:
        parts = line.split()
        if not parts: continue

        symbol = parts[0]
        if symbol not in ATOMIC_NUMBERS:
            raise ValueError(f"Unknown atom '{symbol}' in {filepath}")
        
        z_list.append(ATOMIC_NUMBERS[symbol])
        r_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
    
    return np.array(z_list), np.array(r_list)

def load_dataset(base_dir: str, barriers_file: str = "barriers.txt") -> List[ReactionSample]:
    """
    Load the dataset filtered by method (LCCSD) and reactant complex unconstrained.

    Parameters
    ----------
    base_dir : str
        Path to the base directory
    barriers_file : str, optional
        File containing activation energy data

    Returns
    -------
    List[ReactionSample]
        List of reaction samples
    """
    path = os.path.join(base_dir, barriers_file)
    df = pd.read_csv(path)

    df_clean = df[
        (df["method"] == METHOD) &
        (df["reactant"] == REACTANT) &
        (df["filename_r"].notna())
    ]

    samples = []
    print(f"Loading {len(df_clean)} samples...")

    for _, row in df_clean.iterrows():
        try:
            full_path = os.path.join(base_dir, row["filename_r"])
            Z, R = parse_xyz_file(full_path)

            sample = ReactionSample(
                label=row["label"],
                reaction_type=row["reaction"],
                filename=row["filename_r"],
                activation_energy=float(row["activation"]),
                atoms_Z=Z,
                coords=R
            )
            samples.append(sample)
        except Exception as e:
            print(f"Error when loading {row['label']}: {e}")
    return samples

def compute_sorted_coulomb_matrix(Z: np.ndarray, R: np.ndarray, size: int) -> np.ndarray:
    """
    Create a feature vector from the upper triangular part of the
    sorted Coulomb matrix.

    Parameters
    ----------
    Z : np.ndarray
        Atomic numbers
    R : np.ndarray
        Cartesian coordinates
    size : int
        Maximum number of atoms used for padding
    
    Returns
    -------
    padded : np.ndarray
        Feature vector from matrix padded
    """
    n_atoms = len(Z)

    r1 = R[:, np.newaxis, :]
    r2 = R[np.newaxis, :, :]
    dist = np.sqrt(np.sum((r1 - r2)**2, axis=-1))

    # Coulomb Matrix
    with np.errstate(divide="ignore"):
        mat = np.outer(Z, Z) / dist
    np.fill_diagonal(mat, 0.5 * (Z**2.4))

    row_norms = np.linalg.norm(mat, axis=1)
    idx = np.argsort(row_norms)[::-1]
    mat = mat[idx][:, idx]

    # Padding
    padded = np.zeros((size, size))
    padded[:n_atoms, :n_atoms] = mat

    # Upper triangular
    indices = np.triu_indices(size, k=0)
    return padded[indices]

def get_X_Y(samples: List[ReactionSample]) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Create feature (X) and target (Y) arrays for the ML model,
    including Coulomb matrix features and a reaction-type indicator.

    Parameters
    ----------
    samples : List[ReactionSample]
        List of reaction samples
    
    Returns
    -------
    X : np.ndarray
        Feature matrix ([CM geometry..., reaction-type-bit])
    Y : np.ndarray
        Target (barrier heights)
    """
    max_atoms = max(len(s.atoms_Z) for s in samples)

    X_list = []
    Y_list = []

    for s in samples:
        features = compute_sorted_coulomb_matrix(s.atoms_Z, s.coords, max_atoms)
        reaction_type_bit = 1.0 if s.reaction_type == "sn2" else 0.0
        features = np.concatenate([features, [reaction_type_bit]])
        X_list.append(features)
        Y_list.append(s.activation_energy)
    
    return np.array(X_list), np.array(Y_list), max_atoms

if __name__ == "__main__":
    data = load_dataset("dataset")
    labels = np.array([s.label for s in data])
    X, Y, size = get_X_Y(data)

    print(f"Data ready: X={X.shape}, Y={Y.shape}, MaxAtoms={size}")

    dataset_file = "dataset_XY.npz"
    np.savez_compressed(dataset_file, X=X, Y=Y, size=size, labels=labels)
    print(f"Saved compressed dataset to '{dataset_file}'")