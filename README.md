# Reaction Barrier Prediction using Kernel Ridge Regression

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Educational-orange)

## 🧪 Abstract
This project implements a Machine Learning "Toy Model" to predict activation energies ($E_a$) of $S_N2$ and $E2$ reactions. Inspired by the theoretical findings of my **undergraduate research monograph** (University of Chile), this repository serves as a practical proof-of-concept.

It demonstrates how **Kernel Ridge Regression (KRR)** combined with **Sorted Coulomb Matrices** can estimate reaction barriers in seconds. This approach validates the potential of ML as a computationally efficient complement to expensive *ab initio* methods like LCCSD used in quantum chemistry.

## 📄 Access to Full Monograph
| Version | Status | Description | Link |
| :--- | :--- | :--- | :--- |
| **Official Record** | 🏛️ **Institutional** | Original version submitted for degree qualification (University of Chile). | _Pending official indexing, expected late 2026_
| **Revised Copy** | ✅ **Recommended** | Revised version including minor errata corrections. | [DOI: 10.5281/zenodo.18500404](https://doi.org/10.5281/zenodo.18500404)

## 🚀 Key Results
- **Model:** Kernel Ridge Regression (Laplacian Kernel)
- **Descriptor:** Sorted Coulomb Matrix (Unscaled)
- **Performance:**
    - $R^2$ Score: **0.814**
    - MAE: **4.553 kcal/mol** (chemical accuracy is 1 kcal/mol)
    - RMSE: **6.215 kcal/mol**
    - Time: < 1 minute (training + prediction)

> **Note**: While 'Chemical Accuracy' is defined as 1 kcal/mol, achieving a MAE of ~4.5 kcal/mol using **only reactant geometry** (without expensive Transition State optimization) represents a significant trade-off between precision and computational cost (seconds vs. hours).

![Parity Plot](results_parity_plot.png)
*Figure 1: Parity plot comparing predicted values (KRR) vs. ground truth (LCCSD).*

## ⚙️ Methodology
The model overcomes the challenge of geometric ambiguity (where $S_N2$ and $E2$ reactants look nearly identical) by injecting a feature that encodes the reaction type ($S_N2$ or $E2$) into the input. This improved prediction performance by 0.1 $R^2$ and ~1.5 kcal/mol MAE.
```mermaid
graph LR
   A[/Reactants XYZ Files/] --> B[Coulomb Matrix]
   B --> C[Sorting & Flattening]
   C --> D[Geometric Features]

   E[/barriers.txt File/] --> F[Reaction Type]
   F --> G[One-Hot Bit]
   
   D --> H[/Combined Feature Vector/]
   G --> H
   H --> I[KRR Model]
   I --> J([Predicted Barrier])
```

## 🎓 Academic Context
This project was developed as a practical implementation of the concepts explored in my monograph for the **Academic Degree of Bachiller in Natural and Exact Sciences** at the **Universidad de Chile**.

My monograph *"Aplicación de modelos de machine learning en la predicción de energías de activación de reacciones químicas frente a métodos ab initio"* (Application of Machine Learning models in Predicting Activation Energies of Chemical Reactions vs. Ab Initio Methods), integrates concepts from:
- **Quantum Chemistry:** The Schrödinger equation, Hartree-Fock, Coupled Cluster, and DFT limitations.
- **Machine Learning Theory:** Evaluation of Neural Networks, Gaussian Processes, and other ML models in chemical contexts.

*This repository represents the translation of that academic research into functional code.*

## 📂 Project Overview
- `dataset_loader.py`: Parses barrier heights, XYZ files and generates Coulomb Matrices.
- `train_krr_model.py`: Performs Grid Search, trains the KRR model, and plots the results.
- `dataset/`: Directory for input data

## ⚡ Getting Started

### Prerequisites
Ensure you have Python 3.8+ installed. Install the required dependencies:
```sh
pip install -r requirements.txt
```

### Installation & Usage

1. **Clone repository**
   ```sh
   git clone https://github.com/ZiuBisk/reaction-barrier-prediction.git
   cd reaction-barrier-prediction
   ```

2. **Download the dataset**
   Download "barriers.txt.gz" and "geometries.tgz" (QMrxn20 dataset) from [Materials Cloud](https://doi.org/10.24435/materialscloud:sf-tz).
   - Extract `barriers.txt` into a folder named `dataset` in the root directory.
   - Extract the folder `reactant-complex-unconstrained-conformers` inside the `dataset` folder.

   Your project structure should look like this:
   ```
   reaction-barrier-prediction/
   ├── dataset_loader.py
   ├── train_krr_model.py
   └── dataset/
       ├── barriers.txt
       └── reactant-complex-unconstrained-conformers/
           ├── ... (folders containing xyz files)
   ```

3. **Load dataset**
   ```sh
   python dataset_loader.py
   ```
   *This will generate a `.npz` file with the processed features.*

4. **Train KRR model**
   ```sh
   python train_krr_model.py
   ```

## 📚 References
1. **Dataset**: von Rudorff, G. F., Heinen, S. N., Bragato, M., & von Lilienfeld, O. A. (2020). QMrxn20: Thousands of reactants and transition states for competing E2 and SN2 reactions [Data set]. Materials Cloud.

## Contact
[LinkedIn](https://www.linkedin.com/in/giancarlo-quispe-94a998319)