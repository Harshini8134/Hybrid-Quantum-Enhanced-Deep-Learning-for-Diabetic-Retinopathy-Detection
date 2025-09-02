Step 1  Data Collection & Preprocessing
Use APTOS 2019 Blindness Detection dataset
Resize images (224×224), normalize & augment (rotation, zoom,          brightness)
Step 2  Feature Extraction (Classical DL)
Apply pre-trained CNN (ResNet18/50, EfficientNet)
Extract high-level feature vectors (e.g., 512-dim)
Step 3 Quantum Integration
Map CNN features into a Variational Quantum Circuit (VQC)
Utilize Qiskit for hybrid quantum-classical modeling
Step 4 Hybrid Model Training
CNN for feature extraction + QNN for classification
Optimize with Adam, Cross-Entropy Loss
Target multi-class classification (No_DR, Mild, Moderate, Proliferative DR)
Step 5 Evaluation
Accuracy, Precision, Recall, F1-score, Confusion Matrix
Compare Classical vs Hybrid Quantum results
Step 6  Deployment
Flask-based web app for predictions
Upload retina image → Classify → Generate Report (PDF/CSV)
<img width="1548" height="988" alt="image" src="https://github.com/user-attachments/assets/f8f2be71-7a4a-47b4-8b2a-04f82558d474" />
