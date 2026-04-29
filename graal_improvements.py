# %% [code] cell_01 — Install dependencies and setup
"""
GRAAL Improvement Experiments — External Server Version
Tests: Joint pairwise search, Whitening, (n,k) factorization sweep
On: ESC-50 10cls + 50cls with LAION-CLAP frozen embeddings
"""

import subprocess, sys
import os, random, json
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from pathlib import Path
from collections import defaultdict, Counter
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(exist_ok=True)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: No GPU detected. Embedding extraction will be slow.")
print("Cell 01 OK")

# %% [code] cell_02 — Load LAION-CLAP
from transformers import ClapModel, ClapProcessor

MODEL_NAME = "laion/clap-htsat-unfused"
MODEL_CACHE = Path("./clap_model")

if MODEL_CACHE.exists() and any(MODEL_CACHE.glob("*.bin")) or any(MODEL_CACHE.glob("*.safetensors")):
    print(f"Loading from local cache: {MODEL_CACHE}")
    model_path = str(MODEL_CACHE)
else:
    print(f"Downloading {MODEL_NAME} from HuggingFace (615MB, first time only)...")
    model_path = MODEL_NAME

clap_model = ClapModel.from_pretrained(model_path).to(DEVICE)
clap_processor = ClapProcessor.from_pretrained(model_path)
clap_model.eval()

# Cache locally for future runs
if not MODEL_CACHE.exists():
    print("Saving model to local cache...")
    clap_model.save_pretrained(str(MODEL_CACHE))
    clap_processor.save_pretrained(str(MODEL_CACHE))
    print(f"Cached to {MODEL_CACHE}")

print("Cell 02 OK — LAION-CLAP loaded")

# %% [code] cell_03 — Embedding extraction
@torch.no_grad()
def extract_clap_embedding(waveform, sr=44100, target_sr=48000):
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
    if waveform.dim() > 1 and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if waveform.dim() > 1:
        waveform = waveform.squeeze(0)

    try:
        inputs = clap_processor(audios=waveform.numpy(), sampling_rate=target_sr, return_tensors="pt")
    except TypeError:
        inputs = clap_processor(audio=waveform.numpy(), sampling_rate=target_sr, return_tensors="pt")

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    outputs = clap_model.audio_model(**inputs)
    projected = clap_model.audio_projection(outputs.pooler_output)
    if not isinstance(projected, torch.Tensor):
        projected = projected[0]
    return F.normalize(projected.squeeze(0), dim=-1).cpu()

_t = extract_clap_embedding(torch.randn(48000), sr=48000, target_sr=48000)
EMBED_DIM = _t.shape[0]
print(f"Embedding dim: {EMBED_DIM}")
del _t
print("Cell 03 OK")

# %% [code] cell_04 — Load ESC-50
from datasets import load_dataset

print("Loading ESC-50 from HuggingFace...")
esc50_ds = load_dataset("ashraq/esc50", split="train")
print(f"ESC-50: {len(esc50_ds)} samples, {len(set(esc50_ds['category']))} classes")

esc50_waveforms = {}
esc50_labels = {}
for i in tqdm(range(len(esc50_ds)), desc="Loading ESC-50 audio"):
    s = esc50_ds[i]
    wav = torch.tensor(s['audio']['array'], dtype=torch.float32).unsqueeze(0)
    esc50_waveforms[s['filename']] = (wav, s['audio']['sampling_rate'])
    esc50_labels[s['filename']] = s['category']

print(f"Loaded {len(esc50_waveforms)} clips")
print("Cell 04 OK")

# %% [code] cell_05 — Extract and cache ESC-50 embeddings
CACHE_ESC50 = RESULTS_DIR / "esc50_clap_embeddings.pt"

if CACHE_ESC50.exists():
    print("Loading cached ESC-50 embeddings...")
    cache = torch.load(CACHE_ESC50, weights_only=False)
    esc50_embeddings = cache['embeddings']
    esc50_filenames = cache['filenames']
    esc50_label_list = cache['labels']
else:
    print("Extracting ESC-50 embeddings...")
    esc50_filenames = sorted(esc50_waveforms.keys())
    esc50_label_list = [esc50_labels[f] for f in esc50_filenames]
    emb_list = []
    for f in tqdm(esc50_filenames, desc="ESC-50 embeddings"):
        wav, sr = esc50_waveforms[f]
        emb_list.append(extract_clap_embedding(wav, sr=sr, target_sr=48000))
    esc50_embeddings = torch.stack(emb_list)
    torch.save({
        'embeddings': esc50_embeddings,
        'filenames': esc50_filenames,
        'labels': esc50_label_list
    }, CACHE_ESC50)
    print(f"Saved to {CACHE_ESC50}")

print(f"ESC-50 embeddings: {esc50_embeddings.shape}, {len(set(esc50_label_list))} classes")
print("Cell 05 OK")

# %% [code] cell_06 — Decomposition methods: Cosine, IGD, Joint Pairwise
"""
Three decomposition methods:
1. Cosine baseline (sequential nearest-neighbor)
2. IGD original (greedy Grassmannian projection)
3. Joint pairwise (test all C(C-1)/2 class pairs — eliminates greedy error cascade)
"""

K_SUBSPACE = 4

def make_subspace(emb, k=K_SUBSPACE):
    """Reshape embedding into (d/k, k) and QR orthonormalize."""
    d = emb.shape[0]
    sub_d = d // k
    Z = emb[:sub_d * k].reshape(sub_d, k).float()
    Q, _ = torch.linalg.qr(Z)
    return Q

def grass_sim(Q_a, Q_b):
    """Grassmannian similarity phi = ||Q_a^T Q_b||_F^2"""
    return (torch.norm(Q_a.T @ Q_b, p='fro') ** 2).item()

# --- Method 1: Cosine baseline ---
def cosine_decompose(z_mix, corpus_embs, corpus_labels):
    sims = F.cosine_similarity(z_mix.unsqueeze(0), corpus_embs, dim=-1)
    idx1 = sims.argmax().item()
    label1 = corpus_labels[idx1]
    best_sim2, idx2 = -1, -1
    for i in range(len(corpus_embs)):
        if corpus_labels[i] == label1:
            continue
        if sims[i].item() > best_sim2:
            best_sim2 = sims[i].item()
            idx2 = i
    return label1, corpus_labels[idx2]

# --- Method 2: IGD original (greedy) ---
def igd_decompose(z_mix, corpus_embs, corpus_labels, k=K_SUBSPACE):
    Q_mix = make_subspace(z_mix, k)
    sub_d = Q_mix.shape[0]

    # Step 1: find source 1
    best_sim1, idx1 = -1, -1
    for i in range(len(corpus_embs)):
        Q_i = make_subspace(corpus_embs[i], k)
        s = grass_sim(Q_mix, Q_i)
        if s > best_sim1:
            best_sim1 = s
            idx1 = i
    label1 = corpus_labels[idx1]

    # Step 2-3: orthogonal projection + QR
    Q_s1 = make_subspace(corpus_embs[idx1], k)
    P_perp = torch.eye(sub_d) - Q_s1 @ Q_s1.T
    Z_res = P_perp @ Q_mix
    Q_res, R = torch.linalg.qr(Z_res)
    if torch.any(torch.abs(torch.diag(R)) < 1e-8):
        Q_res = Q_mix

    # Step 4: find source 2
    best_sim2, idx2 = -1, -1
    for i in range(len(corpus_embs)):
        if corpus_labels[i] == label1:
            continue
        Q_i = make_subspace(corpus_embs[i], k)
        s = grass_sim(Q_res, Q_i)
        if s > best_sim2:
            best_sim2 = s
            idx2 = i
    return label1, corpus_labels[idx2]

# --- Method 3: Joint pairwise search ---
def joint_pairwise_decompose(z_mix, class_subspaces, class_labels, k=K_SUBSPACE):
    """
    Test all C(C-1)/2 class pairs. For each pair, compute how well
    their joint subspace explains the mixture.
    Score = ||Q_joint^T @ Q_mix||_F^2
    """
    Q_mix = make_subspace(z_mix, k)
    sub_d = Q_mix.shape[0]

    best_score = -1
    best_pair = (None, None)
    classes = list(class_subspaces.keys())

    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            c1, c2 = classes[i], classes[j]
            Q_joint_raw = torch.cat([class_subspaces[c1], class_subspaces[c2]], dim=1)
            Q_joint, _ = torch.linalg.qr(Q_joint_raw)
            max_cols = min(2 * k, sub_d)
            Q_joint = Q_joint[:, :max_cols]

            score = torch.norm(Q_joint.T @ Q_mix, p='fro') ** 2
            if score.item() > best_score:
                best_score = score.item()
                best_pair = (c1, c2)

    return best_pair[0], best_pair[1]

print("Cell 06 OK — all decomposition methods defined")

# %% [code] cell_07 — Whitening functions
"""
Embedding post-processing:
1. Center (subtract mean)
2. Remove top-k principal components (all-but-the-top)
3. ZCA whitening with regularization
4. L2 normalize
"""

def compute_whitening_params(embeddings, n_remove_pcs=2, zca_reg=0.01):
    mean = embeddings.mean(dim=0)
    centered = embeddings - mean
    U, S, Vt = torch.linalg.svd(centered, full_matrices=False)
    top_pcs = Vt[:n_remove_pcs]
    S_reg = torch.sqrt(S ** 2 + zca_reg)
    W_zca = Vt.T @ torch.diag(1.0 / S_reg) @ Vt
    return {'mean': mean, 'top_pcs': top_pcs, 'W_zca': W_zca}

def apply_whitening(embeddings, params, use_pc_removal=True, use_zca=True):
    x = embeddings - params['mean']
    if use_pc_removal:
        for pc in params['top_pcs']:
            proj = (x @ pc.unsqueeze(1)) * pc.unsqueeze(0)
            x = x - proj
    if use_zca:
        x = x @ params['W_zca'].T
    x = F.normalize(x, dim=-1)
    return x

print("Cell 07 OK — whitening functions defined")

# %% [code] cell_08 — Helper functions for experiments
def build_class_subspaces(embeddings, labels, classes, k=K_SUBSPACE):
    class_to_idx = defaultdict(list)
    for i, l in enumerate(labels):
        class_to_idx[l].append(i)
    subspaces = {}
    for cls in classes:
        centroid = F.normalize(embeddings[class_to_idx[cls]].mean(dim=0), dim=-1)
        subspaces[cls] = make_subspace(centroid, k)
    return subspaces

def evaluate_method(method_fn, mix_embs, mix_labels_a, mix_labels_b, **kwargs):
    correct = 0
    for i in range(len(mix_embs)):
        p1, p2 = method_fn(mix_embs[i], **kwargs)
        if {p1, p2} == {mix_labels_a[i], mix_labels_b[i]}:
            correct += 1
    return correct / len(mix_embs)

def generate_mixtures(waveforms, filenames, labels, class_to_indices, classes, n_mix=400):
    mix_embs, mix_la, mix_lb = [], [], []
    for _ in range(n_mix):
        ca, cb = random.sample(classes, 2)
        ia = random.choice(class_to_indices[ca])
        ib = random.choice(class_to_indices[cb])
        fa, fb = filenames[ia], filenames[ib]
        wa, sra = waveforms[fa]
        wb, srb = waveforms[fb]
        min_len = min(wa.shape[-1], wb.shape[-1])
        wa_n = wa[..., :min_len] / (wa[..., :min_len].abs().max() + 1e-8)
        wb_n = wb[..., :min_len] / (wb[..., :min_len].abs().max() + 1e-8)
        w_mix = 0.5 * wa_n + 0.5 * wb_n
        mix_embs.append(extract_clap_embedding(w_mix, sr=sra, target_sr=48000))
        mix_la.append(ca)
        mix_lb.append(cb)
    return torch.stack(mix_embs), mix_la, mix_lb

print("Cell 08 OK — helpers defined")

# %% [code] cell_09 — ESC-50 10 classes: compare all 5 methods
"""
Compare:
1. Cosine baseline
2. IGD original (greedy)
3. Joint pairwise
4. IGD + whitening
5. Joint pairwise + whitening
"""

print("=" * 70)
print("EXPERIMENT: ESC-50 10 classes — All methods")
print("=" * 70)

all_classes = sorted(set(esc50_label_list))
classes_10 = all_classes[:10]
mask_10 = [l in classes_10 for l in esc50_label_list]
embs_10 = esc50_embeddings[mask_10]
labels_10 = [l for l, m in zip(esc50_label_list, mask_10) if m]
fnames_10 = [f for f, m in zip(esc50_filenames, mask_10) if m]

class_to_indices_10 = defaultdict(list)
for i, l in enumerate(labels_10):
    class_to_indices_10[l].append(i)

print(f"Classes: {classes_10}")
print(f"Corpus: {len(embs_10)} clips")

SEEDS = [42, 123, 456]
N_MIX = 400
results_10 = {m: [] for m in ['cosine', 'igd', 'joint', 'igd_white', 'joint_white']}

for seed in SEEDS:
    set_seed(seed)
    print(f"\n--- Seed {seed} ---")

    mix_embs_t, mix_la, mix_lb = generate_mixtures(
        esc50_waveforms, fnames_10, labels_10, class_to_indices_10, classes_10, N_MIX)
    print(f"Generated {N_MIX} mixtures")

    # Raw embeddings
    class_subs = build_class_subspaces(embs_10, labels_10, classes_10)

    acc = evaluate_method(cosine_decompose, mix_embs_t, mix_la, mix_lb,
                          corpus_embs=embs_10, corpus_labels=labels_10)
    results_10['cosine'].append(acc)
    print(f"  Cosine:         {acc*100:.1f}%")

    acc = evaluate_method(igd_decompose, mix_embs_t, mix_la, mix_lb,
                          corpus_embs=embs_10, corpus_labels=labels_10, k=K_SUBSPACE)
    results_10['igd'].append(acc)
    print(f"  IGD original:   {acc*100:.1f}%")

    acc = evaluate_method(joint_pairwise_decompose, mix_embs_t, mix_la, mix_lb,
                          class_subspaces=class_subs, class_labels=classes_10, k=K_SUBSPACE)
    results_10['joint'].append(acc)
    print(f"  Joint pairwise: {acc*100:.1f}%")

    # Whitened embeddings
    w_params = compute_whitening_params(embs_10, n_remove_pcs=2, zca_reg=0.01)
    embs_10_w = apply_whitening(embs_10, w_params)
    mix_embs_w = apply_whitening(mix_embs_t, w_params)
    class_subs_w = build_class_subspaces(embs_10_w, labels_10, classes_10)

    acc = evaluate_method(igd_decompose, mix_embs_w, mix_la, mix_lb,
                          corpus_embs=embs_10_w, corpus_labels=labels_10, k=K_SUBSPACE)
    results_10['igd_white'].append(acc)
    print(f"  IGD+whitening:  {acc*100:.1f}%")

    acc = evaluate_method(joint_pairwise_decompose, mix_embs_w, mix_la, mix_lb,
                          class_subspaces=class_subs_w, class_labels=classes_10, k=K_SUBSPACE)
    results_10['joint_white'].append(acc)
    print(f"  Joint+whiten:   {acc*100:.1f}%")

print(f"\n{'='*70}")
print(f"SUMMARY: ESC-50 10 classes")
print(f"{'='*70}")
cos_mean = np.mean(results_10['cosine']) * 100
for m in results_10:
    mu = np.mean(results_10[m]) * 100
    std = np.std(results_10[m]) * 100
    ratio = mu / cos_mean if cos_mean > 0 else 0
    print(f"  {m:>15}: {mu:.1f}% ± {std:.1f}%  (ratio vs cosine: {ratio:.2f}×)")

with open(RESULTS_DIR / "esc50_10cls_methods.json", "w") as f:
    json.dump(results_10, f, indent=2)
print("Cell 09 OK")

# %% [code] cell_10 — ESC-50 50 classes: compare all 5 methods
print("=" * 70)
print("EXPERIMENT: ESC-50 50 classes — All methods")
print("=" * 70)

all_classes_50 = sorted(set(esc50_label_list))
embs_50 = esc50_embeddings
labels_50 = esc50_label_list
fnames_50 = esc50_filenames

class_to_indices_50 = defaultdict(list)
for i, l in enumerate(labels_50):
    class_to_indices_50[l].append(i)

results_50 = {m: [] for m in ['cosine', 'igd', 'joint', 'igd_white', 'joint_white']}

for seed in SEEDS:
    set_seed(seed)
    print(f"\n--- Seed {seed} ---")

    mix_embs_t, mix_la, mix_lb = generate_mixtures(
        esc50_waveforms, fnames_50, labels_50, class_to_indices_50, all_classes_50, N_MIX)
    print(f"Generated {N_MIX} mixtures")

    class_subs_50 = build_class_subspaces(embs_50, labels_50, all_classes_50)

    acc = evaluate_method(cosine_decompose, mix_embs_t, mix_la, mix_lb,
                          corpus_embs=embs_50, corpus_labels=labels_50)
    results_50['cosine'].append(acc)
    print(f"  Cosine:         {acc*100:.1f}%")

    acc = evaluate_method(igd_decompose, mix_embs_t, mix_la, mix_lb,
                          corpus_embs=embs_50, corpus_labels=labels_50, k=K_SUBSPACE)
    results_50['igd'].append(acc)
    print(f"  IGD original:   {acc*100:.1f}%")

    acc = evaluate_method(joint_pairwise_decompose, mix_embs_t, mix_la, mix_lb,
                          class_subspaces=class_subs_50, class_labels=all_classes_50, k=K_SUBSPACE)
    results_50['joint'].append(acc)
    print(f"  Joint pairwise: {acc*100:.1f}%")

    w_params_50 = compute_whitening_params(embs_50, n_remove_pcs=2, zca_reg=0.01)
    embs_50_w = apply_whitening(embs_50, w_params_50)
    mix_embs_w = apply_whitening(mix_embs_t, w_params_50)
    class_subs_50_w = build_class_subspaces(embs_50_w, labels_50, all_classes_50)

    acc = evaluate_method(igd_decompose, mix_embs_w, mix_la, mix_lb,
                          corpus_embs=embs_50_w, corpus_labels=labels_50, k=K_SUBSPACE)
    results_50['igd_white'].append(acc)
    print(f"  IGD+whitening:  {acc*100:.1f}%")

    acc = evaluate_method(joint_pairwise_decompose, mix_embs_w, mix_la, mix_lb,
                          class_subspaces=class_subs_50_w, class_labels=all_classes_50, k=K_SUBSPACE)
    results_50['joint_white'].append(acc)
    print(f"  Joint+whiten:   {acc*100:.1f}%")

print(f"\n{'='*70}")
print(f"SUMMARY: ESC-50 50 classes")
print(f"{'='*70}")
cos_mean_50 = np.mean(results_50['cosine']) * 100
for m in results_50:
    mu = np.mean(results_50[m]) * 100
    std = np.std(results_50[m]) * 100
    ratio = mu / cos_mean_50 if cos_mean_50 > 0 else 0
    print(f"  {m:>15}: {mu:.1f}% ± {std:.1f}%  (ratio vs cosine: {ratio:.2f}×)")

with open(RESULTS_DIR / "esc50_50cls_methods.json", "w") as f:
    json.dump(results_50, f, indent=2)
print("Cell 10 OK")

# %% [code] cell_11 — Whitening ablation
"""
Sweep n_remove_pcs and zca_reg on ESC-50 10 classes (seed 42).
"""

print("=" * 70)
print("ABLATION: Whitening parameters — ESC-50 10 classes")
print("=" * 70)

set_seed(42)
mix_embs_abl, mix_la_abl, mix_lb_abl = generate_mixtures(
    esc50_waveforms, fnames_10, labels_10, class_to_indices_10, classes_10, 400)

print(f"{'n_pcs':>6} {'zca_reg':>8} {'IGD':>8} {'Joint':>8}")
print("-" * 40)

ablation_results = []
for n_pcs in [0, 1, 2, 3, 5]:
    for zca_reg in [0.001, 0.01, 0.1, 1.0]:
        params = compute_whitening_params(embs_10, n_remove_pcs=n_pcs, zca_reg=zca_reg)
        e_w = apply_whitening(embs_10, params, use_pc_removal=(n_pcs > 0))
        m_w = apply_whitening(mix_embs_abl, params, use_pc_removal=(n_pcs > 0))
        cs_w = build_class_subspaces(e_w, labels_10, classes_10)

        acc_igd = evaluate_method(igd_decompose, m_w, mix_la_abl, mix_lb_abl,
                                  corpus_embs=e_w, corpus_labels=labels_10, k=K_SUBSPACE)
        acc_joint = evaluate_method(joint_pairwise_decompose, m_w, mix_la_abl, mix_lb_abl,
                                    class_subspaces=cs_w, class_labels=classes_10, k=K_SUBSPACE)

        print(f"{n_pcs:>6} {zca_reg:>8.3f} {acc_igd*100:>7.1f}% {acc_joint*100:>7.1f}%")
        ablation_results.append({'n_pcs': n_pcs, 'zca_reg': zca_reg,
                                 'igd': acc_igd, 'joint': acc_joint})

best_igd = max(ablation_results, key=lambda x: x['igd'])
best_joint = max(ablation_results, key=lambda x: x['joint'])
print(f"\nBest IGD:   n_pcs={best_igd['n_pcs']}, reg={best_igd['zca_reg']} → {best_igd['igd']*100:.1f}%")
print(f"Best Joint: n_pcs={best_joint['n_pcs']}, reg={best_joint['zca_reg']} → {best_joint['joint']*100:.1f}%")

with open(RESULTS_DIR / "whitening_ablation.json", "w") as f:
    json.dump(ablation_results, f, indent=2)
print("Cell 11 OK")

# %% [code] cell_12 — (n,k) factorization sweep
"""
Test different reshape factorizations of the 512-dim embedding.
"""

print("=" * 70)
print("ABLATION: (n,k) factorization — ESC-50 10 classes")
print("=" * 70)

factorizations = [(256, 2), (128, 4), (64, 8), (32, 16)]
acc_cos = evaluate_method(cosine_decompose, mix_embs_abl, mix_la_abl, mix_lb_abl,
                          corpus_embs=embs_10, corpus_labels=labels_10)

print(f"{'(n,k)':>10} {'Gr(n,k) dim':>12} {'IGD':>8} {'Joint':>8} {'Cosine':>8}")
print("-" * 55)

fac_results = []
for n, k in factorizations:
    if n * k > EMBED_DIM:
        continue
    manifold_dim = k * (n - k)
    class_subs_fac = build_class_subspaces(embs_10, labels_10, classes_10, k=k)

    acc_igd = evaluate_method(igd_decompose, mix_embs_abl, mix_la_abl, mix_lb_abl,
                              corpus_embs=embs_10, corpus_labels=labels_10, k=k)
    acc_joint = evaluate_method(joint_pairwise_decompose, mix_embs_abl, mix_la_abl, mix_lb_abl,
                                class_subspaces=class_subs_fac, class_labels=classes_10, k=k)

    print(f"  ({n:>3},{k:>2}) {manifold_dim:>12} {acc_igd*100:>7.1f}% {acc_joint*100:>7.1f}% {acc_cos*100:>7.1f}%")
    fac_results.append({'n': n, 'k': k, 'manifold_dim': manifold_dim,
                        'igd': acc_igd, 'joint': acc_joint, 'cosine': acc_cos})

with open(RESULTS_DIR / "factorization_sweep.json", "w") as f:
    json.dump(fac_results, f, indent=2)
print("Cell 12 OK")

# %% [code] cell_13 — Final summary
print("\n" + "=" * 80)
print("GRAAL IMPROVEMENT EXPERIMENTS — FINAL SUMMARY")
print("=" * 80)

print("\n--- ESC-50 10 classes ---")
cos10 = np.mean(results_10['cosine']) * 100
for m in results_10:
    mu = np.mean(results_10[m]) * 100
    std = np.std(results_10[m]) * 100
    ratio = mu / cos10 if cos10 > 0 else 0
    marker = " ★" if mu == max(np.mean(results_10[k]) * 100 for k in results_10) else ""
    print(f"  {m:>15}: {mu:.1f}% ± {std:.1f}%  ({ratio:.2f}× vs cosine){marker}")

print(f"\n--- ESC-50 50 classes ---")
cos50 = np.mean(results_50['cosine']) * 100
for m in results_50:
    mu = np.mean(results_50[m]) * 100
    std = np.std(results_50[m]) * 100
    ratio = mu / cos50 if cos50 > 0 else 0
    marker = " ★" if mu == max(np.mean(results_50[k]) * 100 for k in results_50) else ""
    print(f"  {m:>15}: {mu:.1f}% ± {std:.1f}%  ({ratio:.2f}× vs cosine){marker}")

print(f"\n--- Previous baselines ---")
print(f"  T5 IGD original (10cls):  82.5%  / Cosine: 65.8%  → 1.25×")
print(f"  T3 IGD original (50cls):  58.6%  / Cosine: 27.3%  → 2.14×")

print(f"\n--- Factorization sweep (10cls, seed 42) ---")
for r in fac_results:
    print(f"  ({r['n']:>3},{r['k']:>2}): IGD={r['igd']*100:.1f}%, Joint={r['joint']*100:.1f}%")

print(f"\n--- Best whitening config ---")
print(f"  IGD:   n_pcs={best_igd['n_pcs']}, reg={best_igd['zca_reg']} → {best_igd['igd']*100:.1f}%")
print(f"  Joint: n_pcs={best_joint['n_pcs']}, reg={best_joint['zca_reg']} → {best_joint['joint']*100:.1f}%")

all_results = {
    'esc50_10cls': results_10,
    'esc50_50cls': results_50,
    'whitening_ablation': ablation_results,
    'factorization_sweep': fac_results,
}
with open(RESULTS_DIR / "all_improvement_results.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)

print(f"\n{'='*80}")
print(f"All results saved to {RESULTS_DIR}")
print("Cell 13 OK — DONE")
