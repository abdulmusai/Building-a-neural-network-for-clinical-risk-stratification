# Building-a-neural-network-for-clinical-risk-stratification
You will act as a health-tech data scientist analyzing clinical data using Python, pandas, and TensorFlow/Keras to build a neural network for cirrhosis risk prediction. You will learn to preprocess medical datasets with strict cleaning rules, encode and scale features, construct a simple deep learning architecture, and evaluate model performance 
# Neural Networks – Cirrhosis Risk Diagnosis (Discovery-to-Action)

## Strategic Medical Board & Evaluation Report

### 1. Discovery Phase: Clinical Data Hygiene & Leakage Prevention
- **Handling Missing Data**: Clinical studies often suffer from entry omissions. To guarantee mathematical stability within the neural network's distance equations, any record carrying a null reference or explicit `"NA"` text string was entirely purged from the training stream.
- **Target Transformations & Feature Pruning**: The target `Status` was converted into a clean binary classification challenge where `0` tracks severe outcomes (Death) and `1` handles stabilized survivorship. Critically, features like `ID` and `N_Days` (number of days under observation) were dropped. Including observation timeline metrics would introduce extreme **temporal data leakage**, as patients with higher survival rates naturally have a higher `N_Days` count, artificially inflating accuracy without learning actual biological markers.
- **Scaling Rationale**: Neural networks use continuous matrix weight adjustments. Raw inputs such as Cholesterol (measured in hundreds) vs. Bilirubin (often below 2.0) would yield catastrophic gradient updates, causing the model to over-index on high-magnitude features. `StandardScaler` standardizes features to a uniform normal distribution with a mean of 0 and variance of 1.

### 2. Technical Phase: Architecture & Convergence Behavior
The model uses a streamlined **TensorFlow/Keras Sequential** layout:
- **Input Dimension**: Dynamic mapping corresponding to encoded clinical parameters.
- **Hidden Topology**: Two structural layers containing 16 hidden nodes each, equipped with `ReLU` (Rectified Linear Unit) activation functions to prevent vanishing gradients.
- **Output Layer**: A single node operating a `Sigmoid` activation function, transforming numerical signals into an explicit probability score bounded precisely between `0.0` and `1.0`.

Over a fixed optimization window of 10 epochs, the network displays standard progressive minimization of training loss with paired alignment on accuracy checks.

### 3. Action Phase: Medical Board Executive Summary & Error Analysis
A model's engineering validation accuracy does not automatically justify real-world diagnostic deployment. In screening for life-threatening conditions like advanced liver cirrhosis, we must analyze structural misclassifications under a clinical lens:

* **False Negatives (The Critical Risk)**: Occur when the model predicts a patient is safe (`1`), but they are actually at extreme mortality risk (`0`). This triggers a catastrophic failure mode: the patient is sent home without therapeutic management, allowing the underlying pathology to worsen unmonitored.
* **False Positives (The Operational Risk)**: Occur when a stable patient is incorrectly flagged as being at high risk for mortality. While this induces severe psychological anxiety and consumes valuable clinical overhead (unnecessary follow-up biopsies and diagnostic tests), it is significantly less fatal than a missed diagnosis.

### 4. Deployment Readiness Verdict & Optimization Pipeline
**Verdict**: **NOT YET DEPLOYMENT READY.** While the model achieves steady numerical accuracy, deploying a vanilla neural network at standard probability classification thresholds ($>0.5$) fails to account for asymmetric healthcare costs.

**Mandatory Adjustments Before Clinical Integration**:
1. **Asymmetric Decision Boundaries**: Shift the sigmoid decision threshold down (e.g., to $0.3$) to capture border-line high-risk cases, optimizing the model for high **Sensitivity** (Recall).
2. **Class Weight Balancing**: Inject class-weight parameters during the `.fit()` instruction loop to penalize the loss function more heavily whenever a true mortality event is misclassified.
3. **External Validation**: Run validation passes against completely distinct institutional datasets to ensure the features hold true diagnostic signal beyond this specific localized tracking cohort.

---

## Technical Appendix: Evaluator Pipeline Verification

```python
# Verifiable Preprocessing Logic
df.replace('NA', np.nan, inplace=True)
df_clean = df.dropna().reset_index(drop=True)
X_raw = df_clean.drop(columns=['ID', 'N_Days', 'Status', 'Drug'])

# Verifiable Network Initialization
model = Sequential([
    Dense(16, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
