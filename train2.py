import torch
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from model.DMAE_Net import DMAE_Net
from dataset.dataset_tools import Load_Data_OSR
from components.loss_fn import DeepMetricLoss
from components.utilsall import save_checkpoint
from components.utilsall import get_distance_threshold
from components.drawing import draw_academic_curves
from datetime import datetime


MODEL_NAME = "DMAE_Net_train2"
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TRAIN_BATCH_SIZE = 32
NUM_EPOCHS = 100
NUM_WORKERS = 4
METRIC_MARGIN = 1.0
DISTANCE_EVAL_MAX_BATCHES = None
root_path = os.path.abspath('.')
dataset_name = 'ManyTx'
dataset_path = './dataset/'
STAGE1_CHECKPOINT = "my_checkpoint_DMAE_Net_train1_encoder_classifier_v2.pth.tar"
TRAIN2_CHECKPOINT = "my_checkpoint_DMAE_Net_train2_dm_block.pth.tar"


def make_dir(path):
    if os.path.exists(path) == False:
        os.makedirs(path)


def prepare_signal(data):
    """
    DMAE_Net 使用 [B, 2, 256]。
    如果数据集仍返回 [B, 256, 2]，这里转置为新格式。
    """
    if data.dim() == 3 and data.size(1) == 256 and data.size(2) == 2:
        data = data.permute(0, 2, 1).contiguous()
    return data


def load_stage1_checkpoint(checkpoint_path, model, device):
    print(f"=> 正在加载第一阶段模型参数: {checkpoint_path}")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"找不到第一阶段 checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print("✅ 第一阶段 DMAE_Net 参数加载成功")


def load_train2_checkpoint(checkpoint_path, model, optimizer, device):
    print(f"=> 正在尝试加载第二阶段断点文件: {checkpoint_path}")
    if not os.path.isfile(checkpoint_path):
        print(f"❌ 找不到第二阶段断点文件: {checkpoint_path}，将从头训练 DM_Block！")
        return 0

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_dm_state_dict"])
    start_epoch = checkpoint["epoch"]
    print(f"✅ 第二阶段断点加载成功！将从第 {start_epoch} 轮继续训练...")
    return start_epoch


def build_cross_class_negative_indices(targets):
    """
    为 batch 中每个样本选择一个不同类别样本的索引，用于构造负样本对。
    如果当前 batch 全部属于同一类别，则退化为 batch 内滚动错配。
    """
    batch_size = targets.size(0)
    device = targets.device
    negative_indices = torch.empty(batch_size, dtype=torch.long, device=device)

    for i in range(batch_size):
        candidates = torch.nonzero(targets != targets[i], as_tuple=False).view(-1)
        if candidates.numel() > 0:
            random_idx = torch.randint(candidates.numel(), (1,), device=device)
            negative_indices[i] = candidates[random_idx]
        else:
            negative_indices[i] = (i + 1) % batch_size

    return negative_indices


def main():
    def train_fn(loader, model, optimizer_dm, loss_metric, scaler, epoch, device=DEVICE):
        model.train()
        model.dp_autoencoder.eval()
        loop = tqdm(loader, desc=f"Train2 Epoch {epoch+1}", mininterval=0.5)
        train_losses = []
        train_pos_distances = []
        train_neg_distances = []

        for batch_idx, (data, targets) in enumerate(loop):
            data = prepare_signal(data).to(device)
            targets = targets.to(device)

            with torch.cuda.amp.autocast():
                origin_embedding, recon_embedding = model(data, stage="train2")

                negative_indices = build_cross_class_negative_indices(targets)
                recon_embedding_negative = recon_embedding[negative_indices]

                pair_left = torch.cat([origin_embedding, origin_embedding], dim=0)
                pair_right = torch.cat([recon_embedding, recon_embedding_negative], dim=0)
                pair_labels = torch.cat([
                    torch.ones(data.size(0), device=device),
                    torch.zeros(data.size(0), device=device)
                ], dim=0)

                loss = loss_metric(
                    pair_left.float(),
                    pair_right.float(),
                    pair_labels
                )

            train_losses.append(loss.item())
            with torch.no_grad():
                pos_distance = torch.norm(origin_embedding - recon_embedding, p=2, dim=1).mean()
                neg_distance = torch.norm(origin_embedding - recon_embedding_negative, p=2, dim=1).mean()
                train_pos_distances.append(pos_distance.item())
                train_neg_distances.append(neg_distance.item())

            optimizer_dm.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer_dm)
            torch.nn.utils.clip_grad_norm_(model.dm_block.parameters(), max_norm=1.0)
            scaler.step(optimizer_dm)
            scaler.update()

            loop.set_postfix(
                metric_loss=loss.item(),
                pos_d=pos_distance.item(),
                neg_d=neg_distance.item()
            )

        return (
            np.mean(train_losses),
            np.mean(train_pos_distances),
            np.mean(train_neg_distances)
        )

    def val_fn(train_loader, test_loader, model, save_dir, num_known, device=DEVICE):
        """
        训练结束后统计原始信号和重构信号经过 DM_Block 后的欧氏距离，并保存散点图。
        """
        def collect_distance(loader, desc):
            distance_values = []
            label_values = []
            loop = tqdm(loader, desc=desc, mininterval=0.5)
            model.eval()
            model.dp_autoencoder.eval()

            with torch.no_grad():
                for batch_idx, (data, targets) in enumerate(loop):
                    if DISTANCE_EVAL_MAX_BATCHES is not None and batch_idx >= DISTANCE_EVAL_MAX_BATCHES:
                        break
                    data = prepare_signal(data).to(device)
                    targets = targets.to(device)
                    _, origin_embedding, recon_embedding = model(data, stage="test")
                    distances = torch.norm(origin_embedding - recon_embedding, p=2, dim=1)
                    distance_values.append(distances.detach().cpu().numpy())
                    label_values.append(targets.detach().cpu().numpy())

            if len(distance_values) == 0:
                return np.array([]), np.array([])
            return (
                np.concatenate(distance_values, axis=0),
                np.concatenate(label_values, axis=0)
            )

        train_distance, train_labels = collect_distance(train_loader, "Collect Train DM Distance")
        test_distance, test_labels = collect_distance(test_loader, "Collect Test DM Distance")

        train_distance_npy = os.path.join(save_dir, "train_dm_distance.npy")
        test_distance_npy = os.path.join(save_dir, "test_dm_distance.npy")
        train_distance_csv = os.path.join(save_dir, "train_dm_distance.csv")
        test_distance_csv = os.path.join(save_dir, "test_dm_distance.csv")

        np.save(train_distance_npy, train_distance)
        np.save(test_distance_npy, test_distance)
        np.savetxt(train_distance_csv, train_distance, delimiter=",", header="distance", comments="")
        np.savetxt(
            test_distance_csv,
            np.stack([test_distance, test_labels], axis=1),
            delimiter=",",
            header="distance,label",
            comments=""
        )

        threshold_path = os.path.join(save_dir, "dm_distance_threshold.txt")
        distance_threshold = get_distance_threshold(
            train_distance,
            percentile=99.73,
            save_path=threshold_path
        )

        train_y = np.arange(len(train_distance))
        test_y = np.arange(len(test_distance))
        known_mask = test_labels < num_known
        unknown_mask = test_labels >= num_known

        plt.figure(figsize=(5, 4), dpi=300)
        plt.scatter(train_distance, train_y, c="red", s=6, alpha=0.85, edgecolors="none")
        plt.axvline(distance_threshold, color="black", linewidth=1.2)
        plt.xlabel("Euclidean distance between original and reconstructed embedding")
        plt.ylabel("Sample index")
        plt.tight_layout()
        train_fig_path = os.path.join(save_dir, "train_dm_distance_scatter.png")
        plt.savefig(train_fig_path, dpi=300, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(6, 4), dpi=300)
        plt.scatter(
            test_distance[known_mask],
            test_y[known_mask],
            c="red",
            s=6,
            alpha=0.85,
            edgecolors="none",
            label="Known"
        )
        plt.scatter(
            test_distance[unknown_mask],
            test_y[unknown_mask],
            c="blue",
            s=6,
            alpha=0.85,
            edgecolors="none",
            label="Unknown"
        )
        plt.axvline(distance_threshold, color="black", linewidth=1.2, label="Threshold")
        plt.xlabel("Euclidean distance between original and reconstructed embedding")
        plt.ylabel("Sample index")
        plt.legend(frameon=False)
        plt.tight_layout()
        test_fig_path = os.path.join(save_dir, "test_dm_distance_scatter.png")
        plt.savefig(test_fig_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"✅ 训练集 DM 距离已保存至: {train_distance_npy} 和 {train_distance_csv}")
        print(f"✅ 测试集 DM 距离已保存至: {test_distance_npy} 和 {test_distance_csv}")
        print(f"✅ DM 距离判别阈值({distance_threshold:.6f})已保存至: {threshold_path}")
        print(f"✅ 训练集 DM 距离散点图已保存至: {train_fig_path}")
        print(f"✅ 测试集 DM 距离散点图已保存至: {test_fig_path}")
        return train_distance, test_distance, test_labels, distance_threshold

    label_known = 9
    label_unknown = 3
    train_loader, valid_loader, test_loader = Load_Data_OSR(
        dataset_name,
        dataset_path,
        batch_size=TRAIN_BATCH_SIZE,
        num_known=label_known,
        num_unknown=label_unknown
    )

    lr_dm = 0.001
    model = DMAE_Net(in_channels=2, num_classes=label_known).to(DEVICE)
    load_stage1_checkpoint(STAGE1_CHECKPOINT, model, DEVICE)
    model.freeze_dp_autoencoder()
    model.dp_autoencoder.eval()

    loss_metric = DeepMetricLoss(margin=METRIC_MARGIN)
    optimizer_dm = optim.Adam(model.dm_block.parameters(), lr=lr_dm)
    scaler = torch.cuda.amp.GradScaler()

    start_epoch = load_train2_checkpoint(
        checkpoint_path=TRAIN2_CHECKPOINT,
        model=model,
        optimizer=optimizer_dm,
        device=DEVICE
    )
    model.freeze_dp_autoencoder()

    make_dir('./work_dirs')
    save_model_file_path = os.path.join(root_path, 'work_dirs', MODEL_NAME)
    make_dir(save_model_file_path)
    save_file_name = os.path.join(save_model_file_path, MODEL_NAME + '.txt')
    save_file = open(save_file_name, 'a')
    save_file.write(
        '\n---------------------------------------start--------------------------------------------------\n'
    )
    save_file.write(datetime.now().strftime("%Y-%m-%d,%H:%M:%S\n"))

    num_epoch = []
    num_train_loss = []
    num_pos_distance = []
    num_neg_distance = []

    for epoch in range(start_epoch, NUM_EPOCHS):
        train_loss, pos_distance, neg_distance = train_fn(
            train_loader,
            model,
            optimizer_dm,
            loss_metric,
            scaler,
            epoch
        )

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_dm_state_dict": optimizer_dm.state_dict(),
            "current_metrics": {
                "train_metric_loss": train_loss,
                "positive_distance": pos_distance,
                "negative_distance": neg_distance
            }
        }
        save_checkpoint(checkpoint, filename=TRAIN2_CHECKPOINT)

        num_epoch.append(epoch + 1)
        num_train_loss.append(train_loss)
        num_pos_distance.append(pos_distance)
        num_neg_distance.append(neg_distance)

        print(
            f"当前epoch:{epoch + 1}  train_metric_loss:{round(train_loss, 6)}"
            f" pos_d:{round(pos_distance, 6)}"
            f" neg_d:{round(neg_distance, 6)}\n"
        )
        save_file.write(
            f"当前epoch:{epoch + 1}  train_metric_loss:{round(train_loss, 6)} "
            f"pos_d:{round(pos_distance, 6)} "
            f"neg_d:{round(neg_distance, 6)}\n"
        )
        save_file.flush()

    drawing_loss = {
        "train_metric_loss": num_train_loss
    }
    draw_academic_curves(
        num_epoch,
        drawing_loss,
        save_path=os.path.join(save_model_file_path, "fig_train2_metric_loss.png"),
        label="Metric Loss"
    )
    drawing_distance = {
        "positive_distance": num_pos_distance,
        "negative_distance": num_neg_distance
    }
    draw_academic_curves(
        num_epoch,
        drawing_distance,
        save_path=os.path.join(save_model_file_path, "fig_train2_distance.png"),
        label="Embedding Distance"
    )
    val_fn(train_loader, test_loader, model, save_model_file_path, label_known, device=DEVICE)

    save_file.write(datetime.now().strftime("%Y-%m-%d, %H:%M:%S\n"))
    save_file.write('\n---------------------------------------end--------------------------------------------------\n')
    save_file.close()


if __name__ == "__main__":
    main()
