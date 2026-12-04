from Config import CLASS_WEIGHT_OPTIONS, MODEL_TYPES, N_TREES, SEED
from dfData import FEATURES, df

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve,
    precision_score, recall_score, f1_score, confusion_matrix,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


# All samples from the same experiment stay in the same partition. 
# The column experiment_id is copied in order to make a much more intuitive column.

def leakage_groups(data):
    """Keep samples together only when they belong to the same experiment."""
    return data['experiment_id'].copy()

def make_splits(data, seed):
    """assigns every sample to training, validation, or testing, while keeping all samples from the same experiment together.
    Fixed ~60/20/20 group partitions, approximately stratified by assay and label."""
    
    strata = data.assay + ':' + data.label.astype(str)  # Chip-seq:0, Chip-seq:1, DNase-seq:0, DNase-seq:1
    
    #Stratified: approximately preserve the category proportions
    #Group-aware: keep each experiment entirely within one partition
    #Separate into 5 folds to take one fold ~20% as test and the rest as development
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    
    development, test = next(outer.split(data[FEATURES], strata, data.leakage_group))
    
    dev = data.iloc[development]
    
    #separate the development set into 4 folds to take one fold ~20% as validation for threshold optimization and the rest as training
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1)
    
    train_local, val_local = next(inner.split(dev[FEATURES], strata.iloc[development],dev.leakage_group))
    
    #labels for each sample indicating which partition it belongs to
    partition = pd.Series('test', index=data.index)
    partition.iloc[development[train_local]] = 'train'
    partition.iloc[development[val_local]] = 'validation'

    # Sanity check
    assert partition.groupby(data.experiment_id).nunique().max() == 1
    for assay in sorted(data.assay.unique()):
        for split in ['train', 'validation', 'test']:
            subset = data.loc[data.assay.eq(assay) & partition.eq(split)]
            if subset.label.nunique() != 2:
                raise ValueError(f'{assay}/{split} needs both released and revoked samples.')

    return partition


def make_model(kind, balanced, seed, trees ): 
    
    """
    Define preprocessing pipelines and models.
    Logistic Regression: training-mean imputation - log1p counts - training-fitted standardization - classifier. 
    Counts are skewed, so the log transformation reduces their dynamic range.
    Random Forest: training-mean imputation - classifier. 
    Both models have fixed/default hyperparameters and unweighted/balanced variants. 
    Balanced class weights are computed from training labels only. 
    """

    weight = 'balanced' if balanced else None
    if kind == 'logistic_regression':
        steps = [('imputer', SimpleImputer(strategy='mean', keep_empty_features=True)),
                ('log_counts', FunctionTransformer(np.log1p, feature_names_out='one-to-one')), 
                ('scaler', StandardScaler()), 
                ('classifier', LogisticRegression(class_weight=weight,random_state=seed))] 
    elif kind == 'random_forest':
        steps = [('imputer', SimpleImputer(strategy='mean', keep_empty_features=True)),
                ('classifier', RandomForestClassifier(n_estimators=trees,class_weight=weight, random_state=seed))]
    else:
        raise ValueError(f'Unknown model: {kind}')
    return Pipeline(steps)


def choose_threshold(y, probability):
    '''
    Select thresholds using source validation only.
    A threshold maximizing F1 is selected on source validation samples. 
    Cross-assay testing reuses that same threshold.
    '''
    precision, recall, thresholds = precision_recall_curve(y, probability)
    score = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.argmax(score)]) 

def metrics(y, probability, threshold):
    prediction = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {'pr_auc_ap': float(average_precision_score(y, probability)), #Average Precision approximation of PR-AUC rather than trapezoidal interpolation.
            'roc_auc': float(roc_auc_score(y, probability)),
            'precision': float(precision_score(y, prediction, zero_division=0)),
            'recall': float(recall_score(y, prediction, zero_division=0)),
            'f1': float(f1_score(y, prediction, zero_division=0)),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def fit_source_models(source_assays, *, data=df):
    """Fit source models and select thresholds on source validation samples."""
    source_assays = sorted(set(source_assays))
    train = data.loc[data.assay.isin(source_assays) & data.partition.eq('train')]
    validation = data.loc[data.assay.isin(source_assays) & data.partition.eq('validation')]

    variants = [(kind, balanced) for kind in MODEL_TYPES for balanced in CLASS_WEIGHT_OPTIONS]
    fitted = {}
    for kind, balanced in variants:
        print('Training:', ', '.join(source_assays), kind, 'balanced=', balanced, flush=True)
        pipeline = make_model(kind, balanced, SEED, N_TREES)
        pipeline.fit(train[FEATURES], train.label)
        probability = pipeline.predict_proba(validation[FEATURES])[:, 1]
        threshold = choose_threshold(validation.label, probability)
        fitted[(kind, balanced)] = {
            'pipeline': pipeline, 'threshold': threshold,
            'source_assays': list(source_assays),
            'train_groups': set(train.leakage_group),
            'validation_groups': set(validation.leakage_group),
            'train_samples': len(train), 'validation_samples': len(validation),
            'validation_metrics': metrics(validation.label, probability, threshold),
        }
        
    return fitted


def evaluate_on_target(bundle, target_assay, setting, kind, balanced, *, data=df):
    '''Evaluate a fitted model on the test split of the target assay.
    Use the pipeline in `bundle` to predict positive-class probabilities
    and its stored threshold to convert them into binary predictions.'''
    
    test = data.loc[data.assay.eq(target_assay) & data.partition.eq('test')]
    probability = bundle['pipeline'].predict_proba(test[FEATURES])[:, 1]
    threshold = bundle['threshold']
    source = ' + '.join(bundle['source_assays'])
    row = {
        'setting': setting, 'source': source, 'target': target_assay,
        'model': kind, 'balanced': balanced, 'threshold': threshold,
        'train_samples': bundle['train_samples'],
        'validation_samples': bundle['validation_samples'],
        'test_samples': len(test), 'test_positives': int(test.label.sum()),
        'test_prevalence': float(test.label.mean()),
        **metrics(test.label, probability, threshold),
    }
    predictions = test[['accession', 'experiment_id', 'organism', 'label']].copy()
    predictions['probability'] = probability
    predictions['prediction'] = (probability >= threshold).astype(int)
    for column in ['setting', 'source', 'target', 'model', 'balanced']:
        predictions[column] = row[column]
    return row, predictions
