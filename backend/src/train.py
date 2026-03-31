"""
NeuralGuard - AI Threat Detection System
Author: Lalitaditya Tickoo
Description: Deep learning model for network traffic anomaly detection
             and cyber threat classification.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score
)
from sklearn.decomposition import PCA
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')


def generate_network_data(n_samples=5000):
    print("=" * 60)
    print("STEP 1: Generating Network Traffic Dataset...")
    print("=" * 60)
    
    np.random.seed(42)
    
    attack_types = ['Normal', 'DDoS', 'Malware', 'Port Scan', 'Brute Force']
    samples_per_class = n_samples // len(attack_types)
    
    data = []
    
    for attack in attack_types:
        if attack == 'Normal':
            duration = np.random.exponential(5, samples_per_class)
            bytes_sent = np.random.normal(500, 200, samples_per_class)
            bytes_received = np.random.normal(1000, 300, samples_per_class)
            packets = np.random.normal(10, 5, samples_per_class)
            packet_size = np.random.normal(64, 20, samples_per_class)
            flow_rate = np.random.normal(100, 30, samples_per_class)
            error_rate = np.random.exponential(0.01, samples_per_class)
            connection_count = np.random.poisson(5, samples_per_class)
            syn_flag = np.random.binomial(1, 0.1, samples_per_class)
            port_diversity = np.random.poisson(3, samples_per_class)
            
        elif attack == 'DDoS':
            duration = np.random.exponential(0.5, samples_per_class)
            bytes_sent = np.random.normal(5000, 1000, samples_per_class)
            bytes_received = np.random.normal(200, 100, samples_per_class)
            packets = np.random.normal(500, 100, samples_per_class)
            packet_size = np.random.normal(40, 10, samples_per_class)
            flow_rate = np.random.normal(5000, 1000, samples_per_class)
            error_rate = np.random.exponential(0.3, samples_per_class)
            connection_count = np.random.poisson(100, samples_per_class)
            syn_flag = np.random.binomial(1, 0.8, samples_per_class)
            port_diversity = np.random.poisson(1, samples_per_class)
            
        elif attack == 'Malware':
            duration = np.random.exponential(20, samples_per_class)
            bytes_sent = np.random.normal(2000, 500, samples_per_class)
            bytes_received = np.random.normal(3000, 800, samples_per_class)
            packets = np.random.normal(50, 20, samples_per_class)
            packet_size = np.random.normal(128, 40, samples_per_class)
            flow_rate = np.random.normal(200, 50, samples_per_class)
            error_rate = np.random.exponential(0.1, samples_per_class)
            connection_count = np.random.poisson(15, samples_per_class)
            syn_flag = np.random.binomial(1, 0.3, samples_per_class)
            port_diversity = np.random.poisson(8, samples_per_class)
            
        elif attack == 'Port Scan':
            duration = np.random.exponential(1, samples_per_class)
            bytes_sent = np.random.normal(100, 50, samples_per_class)
            bytes_received = np.random.normal(50, 30, samples_per_class)
            packets = np.random.normal(200, 50, samples_per_class)
            packet_size = np.random.normal(40, 5, samples_per_class)
            flow_rate = np.random.normal(1000, 200, samples_per_class)
            error_rate = np.random.exponential(0.5, samples_per_class)
            connection_count = np.random.poisson(50, samples_per_class)
            syn_flag = np.random.binomial(1, 0.9, samples_per_class)
            port_diversity = np.random.poisson(50, samples_per_class)
            
        else:  # Brute Force
            duration = np.random.exponential(10, samples_per_class)
            bytes_sent = np.random.normal(300, 100, samples_per_class)
            bytes_received = np.random.normal(400, 150, samples_per_class)
            packets = np.random.normal(100, 30, samples_per_class)
            packet_size = np.random.normal(56, 10, samples_per_class)
            flow_rate = np.random.normal(500, 100, samples_per_class)
            error_rate = np.random.exponential(0.4, samples_per_class)
            connection_count = np.random.poisson(30, samples_per_class)
            syn_flag = np.random.binomial(1, 0.6, samples_per_class)
            port_diversity = np.random.poisson(2, samples_per_class)
        
        for i in range(samples_per_class):
            data.append({
                'duration': max(0.01, duration[i]),
                'bytes_sent': max(0, bytes_sent[i]),
                'bytes_received': max(0, bytes_received[i]),
                'packets': max(1, int(packets[i])),
                'packet_size': max(20, packet_size[i]),
                'flow_rate': max(0, flow_rate[i]),
                'error_rate': min(1, max(0, error_rate[i])),
                'connection_count': max(1, int(connection_count[i])),
                'syn_flag_ratio': min(1, max(0, syn_flag[i])),
                'port_diversity': max(1, int(port_diversity[i])),
                'attack_type': attack
            })
    
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\n  Dataset Shape: {df.shape}")
    print(f"  Total Samples: {len(df)}")
    print(f"\n  Class Distribution:")
    for attack, count in df['attack_type'].value_counts().items():
        print(f"    {attack}: {count} ({count/len(df)*100:.1f}%)")
    
    return df


def explore_data(df):
    print("\n" + "=" * 60)
    print("STEP 2: Exploratory Data Analysis...")
    print("=" * 60)
    
    os.makedirs("backend/plots", exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('NeuralGuard - Network Traffic Analysis', fontsize=16, fontweight='bold')
    
    colors = ['#2ecc71', '#e74c3c', '#f39c12', '#3498db', '#9b59b6']
    
    attack_counts = df['attack_type'].value_counts()
    axes[0, 0].bar(attack_counts.index, attack_counts.values, color=colors, edgecolor='black', linewidth=0.3)
    axes[0, 0].set_title('Attack Type Distribution', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].tick_params(axis='x', rotation=15)
    
    for attack, color in zip(df['attack_type'].unique(), colors):
        subset = df[df['attack_type'] == attack]
        axes[0, 1].hist(subset['bytes_sent'], bins=30, alpha=0.5, label=attack, color=color)
    axes[0, 1].set_title('Bytes Sent Distribution', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Bytes Sent')
    axes[0, 1].legend(fontsize=8)
    
    for attack, color in zip(df['attack_type'].unique(), colors):
        subset = df[df['attack_type'] == attack]
        axes[0, 2].hist(subset['flow_rate'], bins=30, alpha=0.5, label=attack, color=color)
    axes[0, 2].set_title('Flow Rate Distribution', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Flow Rate')
    axes[0, 2].legend(fontsize=8)
    
    for attack, color in zip(df['attack_type'].unique(), colors):
        subset = df[df['attack_type'] == attack]
        axes[1, 0].scatter(subset['bytes_sent'], subset['flow_rate'], alpha=0.3, s=10, label=attack, color=color)
    axes[1, 0].set_title('Bytes Sent vs Flow Rate', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Bytes Sent')
    axes[1, 0].set_ylabel('Flow Rate')
    axes[1, 0].legend(fontsize=8)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=axes[1, 1],
                annot_kws={'size': 6}, square=True)
    axes[1, 1].set_title('Feature Correlation', fontsize=12, fontweight='bold')
    
    axes[1, 2].pie(attack_counts.values, labels=attack_counts.index, colors=colors,
                    autopct='%1.1f%%', startangle=90, textprops={'fontsize': 9})
    axes[1, 2].set_title('Attack Distribution', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('backend/plots/eda_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: backend/plots/eda_analysis.png")


def train_models(df):
    print("\n" + "=" * 60)
    print("STEP 3: Training Models...")
    print("=" * 60)
    
    os.makedirs("backend/models", exist_ok=True)
    
    le = LabelEncoder()
    df['attack_encoded'] = le.fit_transform(df['attack_type'])
    
    feature_cols = ['duration', 'bytes_sent', 'bytes_received', 'packets', 'packet_size',
                    'flow_rate', 'error_rate', 'connection_count', 'syn_flag_ratio', 'port_diversity']
    
    X = df[feature_cols]
    y = df['attack_encoded']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\n  Training set: {len(X_train)} samples")
    print(f"  Testing set:  {len(X_test)} samples")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Classes: {list(le.classes_)}")
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
        'Neural Network': MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42,
                                         early_stopping=True, validation_fraction=0.1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n  --- Training {name} ---")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'accuracy': acc,
            'report': report,
            'confusion_matrix': cm,
            'y_pred': y_pred
        }
        
        print(f"    Accuracy: {acc*100:.2f}%")
        print(f"    Macro F1: {report['macro avg']['f1-score']:.4f}")
    
    best_name = max(results, key=lambda x: results[x]['accuracy'])
    best = results[best_name]
    
    print(f"\n  BEST MODEL: {best_name} ({best['accuracy']*100:.2f}%)")
    
    joblib.dump(best['model'], 'backend/models/model.joblib')
    joblib.dump(scaler, 'backend/models/scaler.joblib')
    joblib.dump(le, 'backend/models/label_encoder.joblib')
    joblib.dump(feature_cols, 'backend/models/feature_names.joblib')
    
    metrics = {
        'best_model': best_name,
        'accuracy': best['accuracy'],
        'classes': list(le.classes_),
        'feature_names': feature_cols,
        'all_results': {name: {'accuracy': r['accuracy'], 'f1': r['report']['macro avg']['f1-score']}
                        for name, r in results.items()}
    }
    
    with open('backend/models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("\n  Saved all models and metrics.")
    
    return results, y_test, le, X_test_scaled


def plot_results(results, y_test, le):
    print("\n" + "=" * 60)
    print("STEP 4: Generating Performance Plots...")
    print("=" * 60)
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('NeuralGuard - Model Performance', fontsize=16, fontweight='bold')
    
    model_names = list(results.keys())
    accuracies = [results[m]['accuracy'] * 100 for m in model_names]
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    
    bars = axes[0].bar(model_names, accuracies, color=colors, edgecolor='black', linewidth=0.3)
    axes[0].set_title('Model Accuracy Comparison', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_ylim(80, 100)
    for bar, acc in zip(bars, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                     f'{acc:.1f}%', ha='center', fontweight='bold')
    
    best_name = max(results, key=lambda x: results[x]['accuracy'])
    cm = results[best_name]['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=le.classes_, yticklabels=le.classes_,
                annot_kws={'size': 10, 'fontweight': 'bold'})
    axes[1].set_title(f'Confusion Matrix ({best_name})', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Actual')
    axes[1].set_xlabel('Predicted')
    axes[1].tick_params(axis='x', rotation=20)
    axes[1].tick_params(axis='y', rotation=0)
    
    best_model = results[best_name]['model']
    if hasattr(best_model, 'feature_importances_'):
        feature_names = joblib.load('backend/models/feature_names.joblib')
        importances = best_model.feature_importances_
        indices = np.argsort(importances)
        axes[2].barh(range(len(indices)), importances[indices], color='#e67e22', edgecolor='black', linewidth=0.3)
        axes[2].set_yticks(range(len(indices)))
        axes[2].set_yticklabels([feature_names[i] for i in indices])
        axes[2].set_title('Feature Importance', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Importance')
    
    plt.tight_layout()
    plt.savefig('backend/plots/model_performance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: backend/plots/model_performance.png")


def main():
    print("\nNEURALGUARD - AI THREAT DETECTION TRAINING PIPELINE\n")
    
    df = generate_network_data(5000)
    explore_data(df)
    results, y_test, le, X_test_scaled = train_models(df)
    plot_results(results, y_test, le)
    
    df.to_csv('backend/models/sample_data.csv', index=False)
    
    best_name = max(results, key=lambda x: results[x]['accuracy'])
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"""
    Best Model: {best_name}
    Accuracy:   {results[best_name]['accuracy']*100:.2f}%
    Classes:    Normal, DDoS, Malware, Port Scan, Brute Force
    
    Backend ready. Now set up the React frontend.
    """)


if __name__ == "__main__":
    main()