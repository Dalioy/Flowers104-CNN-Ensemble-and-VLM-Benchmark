import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def classification_metrics(y_true, y_pred, num_classes=None):
    labels = list(range(num_classes)) if num_classes is not None else None
    p,r,f,_=precision_recall_fscore_support(
        y_true,y_pred,labels=labels,average="macro",zero_division=0)
    return {"accuracy":float(accuracy_score(y_true,y_pred)),"macro_precision":float(p),
            "macro_recall":float(r),"macro_f1":float(f)}
