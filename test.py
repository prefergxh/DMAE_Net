import os
import glob
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from model.DMAE_Net import DMAE_Net
from dataset.dataset_tools import Load_Data_OSR
from components.metric import entropy_from_logits
from components.metric import open_set_classification_metrics
from components.utilsall import load_model
from components.utilsall import get_entropy_threshold
from components.utilsall import get_distance_threshold


os.environ['CUDA_VISIBLE_DEVICES'] = '0'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset_name = 'ManyTx'
dataset_path = './dataset/'
label_known = 9
label_unknown = 3
num_known_classes = label_known
TEST_MAX_BATCHES = None

CHECKPOINT_FILE = "my_checkpoint_DMAE_Net_train2_dm_block.pth.tar"
ENTROPY_THRESHOLD_FILES = [
    "work_dirs/DMAE_Net/entropy_threshold.txt",
    "work_dirs/version1/DMAE_Net/entropy_threshold.txt",
]
ENTROPY_VALUE_FILES = [
    "work_dirs/DMAE_Net/train_entropy.npy",
    "work_dirs/DMAE_Net/train_entropy.csv",
    "work_dirs/version1/DMAE_Net/train_entropy.npy",
    "work_dirs/version1/DMAE_Net/train_entropy.csv",
]
DM_DISTANCE_THRESHOLD_FILES = [
    "work_dirs/DMAE_Net_train2/dm_distance_threshold.txt",
]
DM_DISTANCE_VALUE_FILES = [
    "work_dirs/DMAE_Net_train2/train_dm_distance.npy",
    "work_dirs/DMAE_Net_train2/train_dm_distance.csv",
]


def prepare_signal(data):
    """
    DMAE_Net 使用 [B, 2, 256]。
    如果数据集返回 [B, 256, 2]，这里转置为新格式。
    """
    if data.dim() == 3 and data.size(1) == 256 and data.size(2) == 2:
        data = data.permute(0, 2, 1).contiguous()
    return data


def load_threshold(threshold_files, value_files, threshold_fn, threshold_name):
    threshold_files = list(threshold_files)
    value_files = list(value_files)

    if threshold_name == "entropy":
        threshold_files.extend(glob.glob("work_dirs/**/entropy_threshold.txt", recursive=True))
        value_files.extend(glob.glob("work_dirs/**/train_entropy.npy", recursive=True))
        value_files.extend(glob.glob("work_dirs/**/train_entropy.csv", recursive=True))
    elif threshold_name == "DM distance":
        threshold_files.extend(glob.glob("work_dirs/**/dm_distance_threshold.txt", recursive=True))
        value_files.extend(glob.glob("work_dirs/**/train_dm_distance.npy", recursive=True))
        value_files.extend(glob.glob("work_dirs/**/train_dm_distance.csv", recursive=True))

    for threshold_file in threshold_files:
        if os.path.isfile(threshold_file):
            print(f"使用 {threshold_name} 阈值文件: {threshold_file}")
            with open(threshold_file, "r") as f:
                return float(f.readline().strip())

    for value_file in value_files:
        if os.path.isfile(value_file):
            save_path = threshold_files[0]
            print(f"使用 {threshold_name} 训练集统计文件重新计算阈值: {value_file}")
            return threshold_fn(value_file, percentile=99.73, save_path=save_path)

    raise FileNotFoundError(f"找不到 {threshold_name} 阈值文件或训练集统计文件")


def main():
    train_loader, valid_loader, test_loader = Load_Data_OSR(
        dataset_name,
        dataset_path,
        batch_size=32,
        num_known=label_known,
        num_unknown=label_unknown
    )

    entropy_threshold = load_threshold(
        ENTROPY_THRESHOLD_FILES,
        ENTROPY_VALUE_FILES,
        get_entropy_threshold,
        "entropy"
    )
    dm_distance_threshold = load_threshold(
        DM_DISTANCE_THRESHOLD_FILES,
        DM_DISTANCE_VALUE_FILES,
        get_distance_threshold,
        "DM distance"
    )
    print(f"熵值阈值: {entropy_threshold:.6f}")
    print(f"DM 距离阈值: {dm_distance_threshold:.6f}")

    model = DMAE_Net(in_channels=2, num_classes=num_known_classes).to(DEVICE)
    load_model(CHECKPOINT_FILE, model, device=DEVICE)
    model.eval()

    all_preds = []
    all_targets = []
    all_entropy = []
    all_dm_distance = []
    all_anomaly_scores = []
    all_binary_labels = []

    loop = tqdm(test_loader)
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(loop):
            if TEST_MAX_BATCHES is not None and batch_idx >= TEST_MAX_BATCHES:
                break

            data = prepare_signal(data).to(DEVICE)
            targets = targets.to(DEVICE)

            logits, origin_embedding, recon_embedding = model(data, stage="test")
            entropy = entropy_from_logits(logits.float(), reduction="none")
            dm_distance = torch.norm(origin_embedding - recon_embedding, p=2, dim=1)

            closed_set_preds = logits.argmax(dim=1)
            reject_mask = (entropy > entropy_threshold) & (dm_distance > dm_distance_threshold)
            final_preds = closed_set_preds.clone()
            final_preds[reject_mask] = -1

            all_preds.extend(final_preds.detach().cpu().numpy())
            all_targets.extend(targets.detach().cpu().numpy())
            all_entropy.extend(entropy.detach().cpu().numpy())
            all_dm_distance.extend(dm_distance.detach().cpu().numpy())

            # 同时高于两个阈值越多，越像未知类。
            entropy_score = entropy / (entropy_threshold + 1e-8)
            distance_score = dm_distance / (dm_distance_threshold + 1e-8)
            anomaly_score = torch.minimum(entropy_score, distance_score)
            all_anomaly_scores.extend(anomaly_score.detach().cpu().numpy())
            all_binary_labels.extend((targets >= num_known_classes).long().detach().cpu().numpy())

            current_metrics = open_set_classification_metrics(
                preds=all_preds,
                targets=all_targets,
                num_known=num_known_classes,
                unknown_label=-1
            )
            loop.set_postfix(
                OA=f"{current_metrics['OA'] * 100:.2f}%",
                DR=f"{current_metrics['DR'] * 100:.2f}%",
                ER=f"{current_metrics['ER'] * 100:.2f}%"
            )

    metrics = open_set_classification_metrics(
        preds=all_preds,
        targets=all_targets,
        num_known=num_known_classes,
        unknown_label=-1
    )

    labels_array = np.asarray(all_binary_labels)
    anomaly_scores = np.asarray(all_anomaly_scores)
    if len(np.unique(labels_array)) < 2:
        auc_score = float("nan")
    else:
        auc_score = roc_auc_score(labels_array, anomaly_scores)

    all_entropy = np.asarray(all_entropy)
    all_dm_distance = np.asarray(all_dm_distance)

    print(
        f"DR:{metrics['DR'] * 100:.2f}% "
        f"ER:{metrics['ER'] * 100:.2f}% "
        f"OA:{metrics['OA'] * 100:.2f}% "
        f"AA:{metrics['AA'] * 100:.2f}% "
        f"Kappa:{metrics['Kappa']:.4f}"
    )
    print(
        f"M_unknown:{metrics['M_unknown']} "
        f"M_new:{metrics['M_new']} "
        f"M_old:{metrics['M_old']} "
        f"correct:{metrics['correct']} "
        f"total:{metrics['total']}"
    )
    print(
        f"Entropy mean:{all_entropy.mean():.6f} "
        f"min:{all_entropy.min():.6f} "
        f"max:{all_entropy.max():.6f}"
    )
    print(
        f"DM distance mean:{all_dm_distance.mean():.6f} "
        f"min:{all_dm_distance.min():.6f} "
        f"max:{all_dm_distance.max():.6f}"
    )
    print(f"开集拒识 AUC: {auc_score:.4f}")


if __name__ == "__main__":
    main()
