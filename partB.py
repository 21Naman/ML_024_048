import torch, os, pickle
import numpy as np
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import Normalizer

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=128):
        self.enc = [tokenizer(t, max_length=max_length, padding='max_length',
                              truncation=True, return_tensors='pt') for t in texts]
    def __len__(self): return len(self.enc)
    def __getitem__(self, i):
        return {k: v.squeeze(0) for k, v in self.enc[i].items()}

def extract_embeddings(texts, model, tokenizer, device, batch_size=64):
    dl = DataLoader(TextDataset(texts, tokenizer), batch_size=batch_size, shuffle=False)
    model.eval(); all_cls, all_mean = [], []
    with torch.no_grad():
        for batch in dl:
            ids, mask = batch['input_ids'].to(device), batch['attention_mask'].to(device)
            hs        = model(input_ids=ids, attention_mask=mask).last_hidden_state
            all_cls.append(hs[:, 0, :].cpu().numpy())
            m = mask.unsqueeze(-1).float()
            all_mean.append((hs * m).sum(1).div(m.sum(1).clamp(1e-9)).cpu().numpy())
    return np.vstack(all_cls), np.vstack(all_mean)

def load_or_extract(model_name, splits, device):
    cache = f"{model_name.replace('/','_')}_embeddings.pkl"
    if os.path.exists(cache):
        with open(cache,'rb') as f: return pickle.load(f)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModel.from_pretrained(model_name).half().to(device)
    result    = {}
    for name, texts in splits.items():
        result[f'{name}_cls'], result[f'{name}_mean'] = extract_embeddings(texts, model, tokenizer, device)
        print(f"  {model_name} — {name} done")
    with open(cache,'wb') as f: pickle.dump(result, f)
    return result

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
splits = {'train': X_train, 'val': X_val, 'test': X_test}
norm   = Normalizer('l2')

distilbert = load_or_extract('distilbert-base-uncased', splits, device)
bert       = load_or_extract('bert-base-uncased',       splits, device)

# Normalised arrays ready for downstream models
train_cls_n  = norm.fit_transform(distilbert['train_cls'])
val_cls_n    = norm.transform(distilbert['val_cls'])
test_cls_n   = norm.transform(distilbert['test_cls'])

train_mean_n = norm.fit_transform(distilbert['train_mean'])
val_mean_n   = norm.transform(distilbert['val_mean'])
test_mean_n  = norm.transform(distilbert['test_mean'])

train_labels, val_labels, test_labels = map(np.array, [y_train, y_val, y_test])

print(f"\nDistilBERT CLS  : {train_cls_n.shape}  (train)")
print(f"DistilBERT Mean : {train_mean_n.shape}  (train)")
print(f"BERT CLS        : {bert['train_cls'].shape}  (train)")