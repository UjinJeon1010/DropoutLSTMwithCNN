import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import gc

class OrnsteinUhlenbeckNoise:
    def __init__(self, mu=0.0, theta=0.001, sigma=1.7e-5, dt=0.001, x0=None):
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.dt = dt
        self.x0 = x0
        self.reset()

    def reset(self):
        self.x_prev = self.x0 if self.x0 is not None else 0.0

    def sample(self):
        noise = self.theta * (self.mu - self.x_prev) * self.dt + \
                self.sigma * np.sqrt(self.dt) * np.random.normal()
        self.x_prev += noise
        return self.x_prev

dropout_rate = 0.3
lstm_layers = 3
epochs = 30
learning_rate = 0.0004
batch_size = 64
window_size = 40
horizon = 40
FAULT_START_YAW, FAULT_END_YAW = 200,350
FAULT_START_PITCH, FAULT_END_PITCH = 200,350
FAULT_START_ROLL, FAULT_END_ROLL = 200,350

def load_data():
    base_path = "/Users/ujinjeon/Document/MATLAB/remus_100"

    yaw_df = pd.read_csv(f"{base_path}/remus_yaw_stuck.txt", delimiter="\t")
    pitch_df = pd.read_csv(f"{base_path}/remus_pitch_stuck.txt", delimiter="\t")
    roll_df = pd.read_csv(f"{base_path}/remus_roll_stuck.txt", delimiter="\t")
    
    #yaw_df = pd.read_csv(f"{base_path}/remus_yaw_signal.txt", delimiter="\t")
    #pitch_df = pd.read_csv(f"{base_path}/remus_pitch_signal.txt", delimiter="\t")
    #roll_df = pd.read_csv(f"{base_path}/remus_roll_signal.txt", delimiter="\t")

    yaw_df.columns = ["Time", "Yaw"]
    pitch_df.columns = ["Time", "Pitch"]
    roll_df.columns = ["Time", "Roll"]

    merged_df = yaw_df.merge(pitch_df, on="Time").merge(roll_df, on="Time")

    num_samples = 1500
    original_time = merged_df["Time"].values
    target_time = np.linspace(0, original_time[-1], num_samples)  # align with original duration

    interpolated_yaw = np.interp(target_time, original_time, merged_df["Yaw"])
    interpolated_pitch = np.interp(target_time, original_time, merged_df["Pitch"])
    interpolated_roll = np.interp(target_time, original_time, merged_df["Roll"])

    rescaled_time = np.linspace(0, num_samples - 1, num_samples)

    downsampled_data = pd.DataFrame({
        "Time": rescaled_time,
        "Yaw": interpolated_yaw,
        "Pitch": interpolated_pitch,
        "Roll": interpolated_roll
    })

    return downsampled_data

noisy_imu_rate = load_data()

# Copy before any processing
noisy_imu_rate_original = noisy_imu_rate.copy()

for axis in ["Yaw", "Pitch", "Roll"]:
    ou = OrnsteinUhlenbeckNoise(mu=0.0, theta=0.001, sigma=1.7e-5, dt=0.001)
    ou_noise = np.array([ou.sample() for _ in range(len(noisy_imu_rate))])
    noisy_imu_rate[axis] += ou_noise

# === Step 2: Normalize (StandardScaler applied to each column) ===
yaw_scaler = StandardScaler().fit(noisy_imu_rate[["Yaw"]])
pitch_scaler = StandardScaler().fit(noisy_imu_rate[["Pitch"]])
roll_scaler = StandardScaler().fit(noisy_imu_rate[["Roll"]])

noisy_imu_rate["Yaw"] = yaw_scaler.transform(noisy_imu_rate[["Yaw"]])
noisy_imu_rate["Pitch"] = pitch_scaler.transform(noisy_imu_rate[["Pitch"]])
noisy_imu_rate["Roll"] = roll_scaler.transform(noisy_imu_rate[["Roll"]])


X_yaw, y_yaw, labels_yaw = [], [], []
X_pitch, y_pitch, labels_pitch = [], [], []
X_roll, y_roll, labels_roll = [], [], []

for i in range(len(noisy_imu_rate) - window_size):
    target_idx = min(i + window_size + (horizon - 1), len(noisy_imu_rate) - 1)

    # Yaw
    window_yaw = noisy_imu_rate.iloc[i:i + window_size]["Yaw"].values.reshape(-1, 1)
    target_yaw = noisy_imu_rate.iloc[target_idx]["Yaw"]
    label_yaw = 1 if FAULT_START_YAW <= target_idx <= FAULT_END_YAW else 0

    X_yaw.append(window_yaw)
    y_yaw.append(target_yaw)
    labels_yaw.append(label_yaw)

    # Pitch
    window_pitch = noisy_imu_rate.iloc[i:i + window_size]["Pitch"].values.reshape(-1, 1)
    target_pitch = noisy_imu_rate.iloc[target_idx]["Pitch"]
    label_pitch = 1 if FAULT_START_PITCH <= target_idx <= FAULT_END_PITCH else 0

    X_pitch.append(window_pitch)
    y_pitch.append(target_pitch)
    labels_pitch.append(label_pitch)

    # Roll
    window_roll = noisy_imu_rate.iloc[i:i + window_size]["Roll"].values.reshape(-1, 1)
    target_roll = noisy_imu_rate.iloc[target_idx]["Roll"]
    label_roll = 1 if FAULT_START_ROLL <= target_idx <= FAULT_END_ROLL else 0

    X_roll.append(window_roll)
    y_roll.append(target_roll)
    labels_roll.append(label_roll)
  

X_yaw = np.array(X_yaw)
y_yaw = np.array(y_yaw).reshape(-1, 1)
labels_yaw = np.array(labels_yaw)

X_pitch = np.array(X_pitch)
y_pitch = np.array(y_pitch).reshape(-1, 1)
labels_pitch = np.array(labels_pitch)

X_roll = np.array(X_roll)
y_roll = np.array(y_roll).reshape(-1, 1)
labels_roll = np.array(labels_roll)

train_end = 1000
test_end = len(X_yaw)

X_train_yaw = X_yaw[:train_end]
y_train_yaw = y_yaw[:train_end]
labels_train_yaw = labels_yaw[:train_end]

X_test_yaw = X_yaw[train_end:test_end]
y_test_yaw = y_yaw[train_end:test_end]
labels_test_yaw = labels_yaw[train_end:test_end]

test_end = len(X_pitch)

X_train_pitch = X_pitch[:train_end]
y_train_pitch = y_pitch[:train_end]
labels_train_pitch = labels_pitch[:train_end]

X_test_pitch = X_pitch[train_end:test_end]
y_test_pitch = y_pitch[train_end:test_end]
labels_test_pitch = labels_pitch[train_end:test_end]

test_end = len(X_roll)

X_train_roll = X_roll[:train_end]
y_train_roll = y_roll[:train_end]
labels_train_roll = labels_roll[:train_end]

X_test_roll = X_roll[train_end:test_end]
y_test_roll = y_roll[train_end:test_end]
labels_test_roll = labels_roll[train_end:test_end]

######################################################

X_train_yaw_tensor = torch.FloatTensor(X_train_yaw)
y_train_yaw_tensor = torch.FloatTensor(y_train_yaw)
labels_train_yaw_tensor = torch.FloatTensor(labels_train_yaw)

X_test_yaw_tensor = torch.FloatTensor(X_test_yaw)
y_test_yaw_tensor = torch.FloatTensor(y_test_yaw)
labels_test_yaw_tensor = torch.FloatTensor(labels_test_yaw)

yaw_train_dataset = TensorDataset(X_train_yaw_tensor, y_train_yaw_tensor, labels_train_yaw_tensor)
yaw_test_dataset = TensorDataset(X_test_yaw_tensor, y_test_yaw_tensor, labels_test_yaw_tensor)

yaw_train_loader = DataLoader(yaw_train_dataset, batch_size=batch_size, shuffle=True)
yaw_test_loader = DataLoader(yaw_test_dataset, batch_size=batch_size, shuffle=False)

##

X_train_pitch_tensor = torch.FloatTensor(X_train_pitch)
y_train_pitch_tensor = torch.FloatTensor(y_train_pitch)
labels_train_pitch_tensor = torch.FloatTensor(labels_train_pitch)

X_test_pitch_tensor = torch.FloatTensor(X_test_pitch)
y_test_pitch_tensor = torch.FloatTensor(y_test_pitch)
labels_test_pitch_tensor = torch.FloatTensor(labels_test_pitch)

pitch_train_dataset = TensorDataset(X_train_pitch_tensor, y_train_pitch_tensor, labels_train_pitch_tensor)
pitch_test_dataset = TensorDataset(X_test_pitch_tensor, y_test_pitch_tensor, labels_test_pitch_tensor)

pitch_train_loader = DataLoader(pitch_train_dataset, batch_size=batch_size, shuffle=True)
pitch_test_loader = DataLoader(pitch_test_dataset, batch_size=batch_size, shuffle=False)

##

X_train_roll_tensor = torch.FloatTensor(X_train_roll)
y_train_roll_tensor = torch.FloatTensor(y_train_roll)
labels_train_roll_tensor = torch.FloatTensor(labels_train_roll)

X_test_roll_tensor = torch.FloatTensor(X_test_roll)
y_test_roll_tensor = torch.FloatTensor(y_test_roll)
labels_test_roll_tensor = torch.FloatTensor(labels_test_roll)

roll_train_dataset = TensorDataset(X_train_roll_tensor, y_train_roll_tensor, labels_train_roll_tensor)
roll_test_dataset = TensorDataset(X_test_roll_tensor, y_test_roll_tensor, labels_test_roll_tensor)

roll_train_loader = DataLoader(roll_train_dataset, batch_size=batch_size, shuffle=True)
roll_test_loader = DataLoader(roll_test_dataset, batch_size=batch_size, shuffle=False)

class CNNLSTMWithDropoutCell(nn.Module):
    def __init__(self, in_dim, hid_dim, p_drop):
        super().__init__()
        self.p = p_drop
        # one big weight matrix per gate (input + recurrent)
        self.W_i = nn.Linear(in_dim+hid_dim, hid_dim)
        self.W_f = nn.Linear(in_dim+hid_dim, hid_dim)
        self.W_o = nn.Linear(in_dim+hid_dim, hid_dim)
        self.W_g = nn.Linear(in_dim+hid_dim, hid_dim)   # candidate
        self.register_buffer('mask', None)

    def _locked_mask(self, x):
        """draw a mask once per sequence"""
        if self.training and self.mask is None:
            self.mask = (torch.rand_like(x[:, :1]) > self.p).float() \
                        / (1.0 - self.p)
        return self.mask if self.training else 1.0

    def forward(self, x_t, h_c_prev):
        h_prev, c_prev = h_c_prev
        # concatenate input and hidden, then apply SAME mask
        concat = torch.cat([x_t, h_prev], dim=-1)
        m = self._locked_mask(concat)
        concat = concat * m           # masks both x_t and h_prev
        i = torch.sigmoid(self.W_i(concat))
        f = torch.sigmoid(self.W_f(concat))
        o = torch.sigmoid(self.W_o(concat))
        g = torch.tanh   (self.W_g(concat))
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c
    def reset_mask(self):
        self.mask = None

class VariationalLSTM(nn.Module):
    def __init__(self, in_dim, hid_dim, num_layers, p_drop):
        super().__init__()
        self.layers = nn.ModuleList([
            CNNLSTMWithDropoutCell(in_dim if l == 0 else hid_dim,
                                   hid_dim, p_drop)
            for l in range(num_layers)
        ])

    def forward(self, x):                    # x: [B, T, D]
        B, T, _ = x.size()
        h = x                                # sequence that flows through layers
        for layer in self.layers:
            layer.reset_mask()               # one locked mask per layer
            h_t = c_t = torch.zeros(B, layer.W_i.out_features,
                                     device=x.device, dtype=x.dtype)
            out_steps = []
            for t in range(T):               # time loop
                h_t, c_t = layer(h[:, t, :], (h_t, c_t))
                out_steps.append(h_t)
            h = torch.stack(out_steps, dim=1)  # new [B, T, hid_dim] for next layer
        return h                          # final sequence output

class CNNLSTMWithDropout(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, output_size=1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=1),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=1)
        )
        self.feat_drop = nn.Dropout(dropout_rate)

        self.lstm = VariationalLSTM(in_dim=128,
                                    hid_dim=hidden_size,
                                    num_layers=lstm_layers,
                                    p_drop=dropout_rate)

        self.fc1      = nn.Linear(hidden_size, 64)
        self.dropout  = nn.Dropout(dropout_rate)
        self.fc_mean  = nn.Linear(64, output_size)
        self.fc_var   = nn.Linear(64, output_size)
        self.fc_class = nn.Linear(64, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)               # [B, T, 1] → [B, 1, T]
        cnn_out = self.cnn(x)                # [B, 128, T]
        cnn_out = cnn_out.permute(0, 2, 1)   # [B, T, 128]

        if self.training:                    # locked feature-dropout
            mask = self.feat_drop(torch.ones_like(cnn_out[:, 0, :]))
            cnn_out = cnn_out * mask.unsqueeze(1)

        lstm_seq = self.lstm(cnn_out)        # [B, T, hidden]
        out = lstm_seq[:, -1, :]             # last time step
        out = torch.relu(self.fc1(out))
        out = self.dropout(out)              # MC-dropout in dense layer

        mean_out  = self.fc_mean(out)
        var_out   = torch.exp(self.fc_var(out))
        class_out = self.fc_class(out).squeeze(-1)
        return mean_out.squeeze(-1), var_out.squeeze(-1), class_out




model_yaw = CNNLSTMWithDropout(hidden_size=64,output_size = 1)  # your updated single-axis model
optimizer = optim.Adam(model_yaw.parameters(), lr=learning_rate, weight_decay=1e-4)
class_criterion = nn.CrossEntropyLoss()
prev_mean_output = None

for epoch in tqdm(range(epochs), desc='Yaw Model Epoch'):
    model_yaw.train()
    for batch_X, batch_y, batch_label in yaw_train_loader:
        optimizer.zero_grad()

        mean_output, var_output, class_output = model_yaw(batch_X)
        pred_loss = 0.5 * torch.mean(((mean_output - batch_y.squeeze())**2) / var_output + torch.log(var_output))
        class_loss = class_criterion(class_output, batch_label.float())  # no squeeze or unsqueeze here

        if prev_mean_output is not None and prev_mean_output.shape == mean_output.shape:
            kl_term = torch.mean((mean_output - prev_mean_output)**2)
        else:
            kl_term = 0.0

        l1_lambda = 1e-5
        l1_norm = sum(p.abs().sum() for p in model_yaw.parameters())

        total_loss = pred_loss + 0.01 * class_loss + 0.01 * kl_term + l1_lambda * l1_norm
        total_loss.backward()
        optimizer.step()
        prev_mean_output = mean_output.detach()

    if epoch % 20 == 0:
        print(f"[Yaw] Epoch {epoch} Loss: {total_loss.item():.4f}")
        
        
model_pitch = CNNLSTMWithDropout(hidden_size=64,output_size = 1)  # your updated single-axis model
optimizer = optim.Adam(model_pitch.parameters(), lr=learning_rate, weight_decay=1e-4)
class_criterion = nn.CrossEntropyLoss()
prev_mean_output = None

for epoch in tqdm(range(epochs), desc='Pitch Model Epoch'):
    model_pitch.train()
    for batch_X, batch_y, batch_label in pitch_train_loader:
        optimizer.zero_grad()

        mean_output, var_output, class_output = model_pitch(batch_X)
        pred_loss = 0.5 * torch.mean(((mean_output - batch_y.squeeze())**2) / var_output + torch.log(var_output))
        class_loss = class_criterion(class_output, batch_label.float())  # no squeeze or unsqueeze here

        if prev_mean_output is not None and prev_mean_output.shape == mean_output.shape:
            kl_term = torch.mean((mean_output - prev_mean_output)**2)
        else:
            kl_term = 0.0

        l1_lambda = 1e-5
        l1_norm = sum(p.abs().sum() for p in model_pitch.parameters())

        total_loss = pred_loss + 0.01 * class_loss + 0.01 * kl_term + l1_lambda * l1_norm
        total_loss.backward()
        optimizer.step()
        prev_mean_output = mean_output.detach()

    if epoch % 20 == 0:
        print(f"[Pitch] Epoch {epoch} Loss: {total_loss.item():.4f}")
        

model_roll = CNNLSTMWithDropout(hidden_size=64,output_size = 1)  # your updated single-axis model
optimizer = optim.Adam(model_roll.parameters(), lr=learning_rate, weight_decay=1e-4)
class_criterion = nn.CrossEntropyLoss()
prev_mean_output = None

for epoch in tqdm(range(epochs), desc='roll Model Epoch'):
    model_roll.train()
    for batch_X, batch_y, batch_label in roll_train_loader:
        optimizer.zero_grad()

        mean_output, var_output, class_output = model_roll(batch_X)
        pred_loss = 0.5 * torch.mean(((mean_output - batch_y.squeeze())**2) / var_output + torch.log(var_output))
        class_loss = class_criterion(class_output, batch_label.float())  # no squeeze or unsqueeze here

        if prev_mean_output is not None and prev_mean_output.shape == mean_output.shape:
            kl_term = torch.mean((mean_output - prev_mean_output)**2)
        else:
            kl_term = 0.0

        l1_lambda = 1e-5
        l1_norm = sum(p.abs().sum() for p in model_roll.parameters())

        total_loss = pred_loss + 0.01 * class_loss + 0.01 * kl_term + l1_lambda * l1_norm
        total_loss.backward()
        optimizer.step()
        prev_mean_output = mean_output.detach()

    if epoch % 20 == 0:
        print(f"[Roll] Epoch {epoch} Loss: {total_loss.item():.4f}")


model_yaw.eval()
with torch.no_grad():
    mean_yaw_output, var_yaw_output, class_yaw_output = model_yaw(X_test_yaw_tensor)

    predicted_probs_yaw = torch.sigmoid(class_yaw_output).cpu().numpy()
    predicted_labels_yaw = (predicted_probs_yaw > 0.5).astype(int)
    predicted_model_fault_indices_yaw = np.where(predicted_labels_yaw == 1)[0]

    mean_yaw_np = mean_yaw_output.cpu().numpy()
    var_yaw_np = var_yaw_output.cpu().numpy()

model_pitch.eval()
with torch.no_grad():
    mean_pitch_output, var_pitch_output, class_pitch_output = model_pitch(X_test_pitch_tensor)

    predicted_probs_pitch = torch.sigmoid(class_pitch_output).cpu().numpy()
    predicted_labels_pitch = (predicted_probs_pitch > 0.5).astype(int)
    predicted_model_fault_indices_pitch = np.where(predicted_labels_pitch == 1)[0]

    mean_pitch_np = mean_pitch_output.cpu().numpy()
    var_pitch_np = var_pitch_output.cpu().numpy()
    
model_roll.eval()
with torch.no_grad():
    mean_roll_output, var_roll_output, class_roll_output = model_roll(X_test_roll_tensor)

    predicted_probs_roll = torch.sigmoid(class_roll_output).cpu().numpy()
    predicted_labels_roll = (predicted_probs_roll > 0.5).astype(int)
    predicted_model_fault_indices_roll = np.where(predicted_labels_roll == 1)[0]

    mean_roll_np = mean_roll_output.cpu().numpy()
    var_roll_np = var_roll_output.cpu().numpy()
    
def extract_lstm_features_single(model, data_loader):
    model.eval()
    feats = []
    with torch.no_grad():
        for batch_X, _, _ in data_loader:
            cnn = model.cnn(batch_X.permute(0, 2, 1))   # [B,128,T]
            seq = model.lstm(cnn.permute(0, 2, 1))      # [B,T,H]
            feats.append(seq[:, -1, :].cpu().numpy())   # last time step
    return np.concatenate(feats)


lstm_feats_yaw_train = extract_lstm_features_single(model_yaw, yaw_train_loader)
lstm_feats_yaw_test = extract_lstm_features_single(model_yaw, yaw_test_loader)

lstm_feats_pitch_train = extract_lstm_features_single(model_pitch, pitch_train_loader)
lstm_feats_pitch_test = extract_lstm_features_single(model_pitch, pitch_test_loader)

lstm_feats_roll_train = extract_lstm_features_single(model_roll, roll_train_loader)
lstm_feats_roll_test = extract_lstm_features_single(model_roll, roll_test_loader)

def predict_with_uncertainty(model, x, n_samples=20, eps=1e-6, max_std=1e3):
    was_training = model.training
    model.train()

    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            mean_out, var_out, _ = model(x)
            var_out = torch.nan_to_num(var_out, nan=1.0, posinf=max_std, neginf=max_std)
            var_out = torch.clamp(var_out, min=eps, max=max_std)

            std = torch.sqrt(var_out) 
            predictions.append(torch.normal(mean_out,std))
            
    predictions = torch.stack(predictions)
    mean_preds = predictions.mean(dim=0).cpu().numpy()
    var_preds  = predictions.var(dim=0).cpu().numpy()

    model.train(was_training)

    return mean_preds, var_preds

mean_yaw_pred, var_yaw_pred = predict_with_uncertainty(model_yaw, X_test_yaw_tensor)
mean_pitch_pred, var_pitch_pred = predict_with_uncertainty(model_pitch, X_test_pitch_tensor)
mean_roll_pred, var_roll_pred = predict_with_uncertainty(model_roll, X_test_roll_tensor)

std_yaw_pred = np.sqrt(var_yaw_pred)
std_pitch_pred = np.sqrt(var_pitch_pred)
std_roll_pred = np.sqrt(var_roll_pred)

axes = ["Yaw", "Pitch", "Roll"]
scalers = [yaw_scaler, pitch_scaler, roll_scaler]
axis_indices = [0, 1, 2]

mean_predictions_original = []
lower_bounds_original = []
upper_bounds_original = []
uncertainty_ranges = {}
z_scores = {}
lstm_feats = {}
mean_predictions_list = []
lower_bounds_list = []
upper_bounds_list = []

def process_axis(model, test_loader, scaler, mean_pred, std_pred, axis_name):
    mean = mean_pred.reshape(-1, 1)
    std = std_pred.reshape(-1, 1)

    lower = mean - 1.96 * std
    upper = mean + 1.96 * std

    mean_inv = scaler.inverse_transform(mean).flatten()
    lower_inv = scaler.inverse_transform(lower).flatten()
    upper_inv = scaler.inverse_transform(upper).flatten()

    mean_predictions_list.append(mean_inv)
    lower_bounds_list.append(lower_inv)
    upper_bounds_list.append(upper_inv)

    uncertainty = upper_inv - lower_inv
    uncertainty_ranges[axis_name] = uncertainty
    z_scores[axis_name] = np.abs(zscore(uncertainty))


process_axis(model_yaw, yaw_test_loader, yaw_scaler, mean_yaw_pred, std_yaw_pred, "Yaw")
process_axis(model_pitch, pitch_test_loader, pitch_scaler, mean_pitch_pred, std_pitch_pred, "Pitch")
process_axis(model_roll, roll_test_loader, roll_scaler, mean_roll_pred, std_roll_pred, "Roll")

mean_predictions_original = np.stack(mean_predictions_list, axis=1)
lower_bounds_original = np.stack(lower_bounds_list, axis=1)
upper_bounds_original = np.stack(upper_bounds_list, axis=1)

zscore_yaw = z_scores["Yaw"]
zscore_pitch = z_scores["Pitch"]
zscore_roll = z_scores["Roll"]

threshold = 5.0

fault_indices_yaw = np.where(zscore_yaw > threshold)[0]
fault_indices_pitch = np.where(zscore_pitch > threshold)[0]
fault_indices_roll = np.where(zscore_roll > threshold)[0]

signal_segment_yaw = noisy_imu_rate_original["Yaw"].values[train_end + window_size:train_end + window_size + len(mean_predictions_original)]
signal_segment_pitch = noisy_imu_rate_original["Pitch"].values[train_end + window_size:train_end + window_size + len(mean_predictions_original)]
signal_segment_roll = noisy_imu_rate_original["Roll"].values[train_end + window_size:train_end + window_size + len(mean_predictions_original)]

W          = 20
min_ratio  = 0.7

fault_indices_confidence_yaw = np.where(
    (signal_segment_yaw < lower_bounds_original[:, 0]) |
    (signal_segment_yaw > upper_bounds_original[:, 0])
)[0]

fault_indices_confidence_pitch = np.where(
    (signal_segment_pitch < lower_bounds_original[:, 1]) |
    (signal_segment_pitch > upper_bounds_original[:, 1])
)[0]

fault_indices_confidence_roll = np.where(
    (signal_segment_roll < lower_bounds_original[:, 2]) |
    (signal_segment_roll > upper_bounds_original[:, 2])
)[0]



def observe_clustering_pattern(features, start_idx, end_idx, n_clusters=4):
    feature_window = features[start_idx:end_idx]

    if feature_window.shape[0] < n_clusters:
        n_clusters = feature_window.shape[0]
        
    if feature_window.shape[0] <= 1:
        return np.zeros(feature_window.shape[0]), np.zeros((n_clusters, feature_window.shape[1]))

    kmeans = KMeans(n_clusters=n_clusters)
    kmeans.fit(feature_window)
    labels = kmeans.labels_

    return labels, kmeans.cluster_centers_

lstm_feats_yaw = extract_lstm_features_single(model_yaw, yaw_test_loader)
lstm_feats_pitch = extract_lstm_features_single(model_pitch, pitch_test_loader)
lstm_feats_roll = extract_lstm_features_single(model_roll, roll_test_loader)


def run_triplex_fault_logic(triplex_start_time, triggered_axes, horizon=20):
    if triplex_start_time is None:
        print("No Triplex Fault trigger detected yet.")
        return

    # Each summary_* must contain (detection_time, fault_type) from main_process
    def extract_detection_times(summary, label):
        return [t for t, lbl in summary if lbl == label]

    hardover_times = {
        "Yaw": extract_detection_times(summary_yaw, "Hardover Failure"),
        "Pitch": extract_detection_times(summary_pitch, "Hardover Failure"),
        "Roll": extract_detection_times(summary_roll, "Hardover Failure")
    }

    short_circuit_times = {
        "Yaw": extract_detection_times(summary_yaw, "Short Circuit"),
        "Pitch": extract_detection_times(summary_pitch, "Short Circuit"),
        "Roll": extract_detection_times(summary_roll, "Short Circuit")
    }

    # === Check for Mechanical Damper Failure ===
    ho_valid_times = [t[0] for t in hardover_times.values() if t]
    sc_valid_times = [t[0] for t in short_circuit_times.values() if t]

    final_label = None
    if len(ho_valid_times) == 3 and max(ho_valid_times) - min(ho_valid_times) <= 20:
        final_label = "Mechanical Damper Failure"
        print(f"@ Detected Triplex Fault from time {triplex_start_time:.2f}: {final_label}")
              
    elif len(sc_valid_times) == 3 and max(sc_valid_times) - min(sc_valid_times) <= 20:
        final_label = "IMU Sensor Failure"
        print(f"@ Detected Triplex Fault from time {triplex_start_time:.2f}: {final_label}")
    else:
        print("nothing")

def main_process(features, zscore_score, baseline_center, main_fault_indices=None, axis_name='Unknown',
                 zscore_score_threshold=9.0, force_trigger=False):

    print(f"\n Processing axis: {axis_name}")

    window_size      = 20
    half_w           = window_size // 2
    last_report_idx  = None
    triggered        = False
    triplex_start    = None
    summary          = []

    if main_fault_indices is not None:
        fault_indices = np.asarray(main_fault_indices, dtype=int)
    else:
        fault_indices = np.where(zscore_score > zscore_score_threshold)[0]

    for fault_idx in fault_indices:
        prediction_idx = fault_idx + window_size
        if prediction_idx >= len(features):
            continue

        if last_report_idx is not None and fault_idx - last_report_idx < window_size:
            continue

        start_idx = max(0, prediction_idx - half_w)
        end_idx   = min(prediction_idx + half_w, len(features))
        feat_win  = features[start_idx:end_idx]
        
                
        if feat_win.shape[0] < 4:
            continue

        labels, centers = observe_clustering_pattern(features,
                                                     start_idx, end_idx,
                                                     n_clusters=4)
        
        spread = np.linalg.norm(centers - baseline_center, axis=1)

        short_circuit_clusters = np.where(spread < 0.5)[0]
        hardover_clusters      = np.where(spread > 2.0)[0]

        count_short_circuit = np.sum(np.isin(labels, short_circuit_clusters))
        count_hardover      = np.sum(np.isin(labels, hardover_clusters))
        
        
        fault_type = "Normal/No Fault"
        if count_short_circuit >= 0.8 * len(labels):
            fault_type = "Short Circuit"
        elif count_hardover >= 0.8 * len(labels):
            fault_type = "Hardover Failure"
        else:
            fault_type = "Nuisance failure"
        
        det_time = noisy_imu_rate_original["Time"].iloc[train_end + fault_idx]
        id_time = noisy_imu_rate_original["Time"].iloc[train_end + fault_idx + window_size]

        if fault_type != "Normal/No Fault":
            print(f"Fault is detected on {axis_name} at time {det_time:.2f}")
            print(f"Fault is identified on {axis_name} at time {id_time:.2f}: {fault_type}")
            triggered       = True
            last_report_idx = fault_idx
            if triplex_start is None:
                triplex_start = id_time

        summary.append((id_time, fault_type))

    return summary, triggered, triplex_start


def prioritize_and_identify(axis_name,
                             model_faults,
                             zscore_faults,
                             confidence_faults,
                             feats,
                             zscore_score,
                             baseline_center):

    joint_faults = np.intersect1d(model_faults, confidence_faults)

    if len(joint_faults):
        print(f"[{axis_name}] primary identification")
        return main_process(
            feats, zscore_score,
            baseline_center=baseline_center,
            main_fault_indices=joint_faults,
            axis_name=axis_name)

    elif len(confidence_faults):
        print(f"[{axis_name}] secondary identification")
        return main_process(
            feats, zscore_score,
            baseline_center=baseline_center,
            main_fault_indices=confidence_faults,
            axis_name=axis_name)

    elif len(zscore_faults):
        print(f"[{axis_name}] last identification")
        return main_process(
            feats, zscore_score,
            baseline_center=baseline_center,
            main_fault_indices=zscore_faults,
            axis_name=axis_name)

    print(f"[{axis_name}] No fault candidates.")
    return [], False, None


triplex_times = []
triggered_axes = []


def filter_faults_by_interval(summary, min_interval=100.0):
    filtered = []
    last_time = None
    for t, label in summary:
        if label != "Hardover Failure":
            continue
        if last_time is None or (t - last_time) >= min_interval:
            filtered.append((t, label))
            last_time = t
    return filtered


lstm_feats_yaw_train = extract_lstm_features_single(model_yaw, yaw_train_loader)
lstm_feats_yaw_test = extract_lstm_features_single(model_yaw, yaw_test_loader)

lstm_feats_pitch_train = extract_lstm_features_single(model_pitch, pitch_train_loader)
lstm_feats_pitch_test = extract_lstm_features_single(model_pitch, pitch_test_loader)

lstm_feats_roll_train = extract_lstm_features_single(model_roll, roll_train_loader)
lstm_feats_roll_test = extract_lstm_features_single(model_roll, roll_test_loader)

healthy_mask_yaw   = labels_train_yaw   == 0
healthy_mask_pitch = labels_train_pitch == 0
healthy_mask_roll  = labels_train_roll  == 0

baseline_means = dict(
    Yaw   = lstm_feats_yaw_train  [healthy_mask_yaw  ].mean(axis=0),
    Pitch = lstm_feats_pitch_train[healthy_mask_pitch].mean(axis=0),
    Roll  = lstm_feats_roll_train [healthy_mask_roll ].mean(axis=0)
)
zscore_scores_dict = {
    'Yaw': zscore_yaw,
    'Pitch': zscore_pitch,
    'Roll': zscore_roll
}

summary_yaw, triggered_yaw, triplex_time_yaw = prioritize_and_identify(
    "Yaw",
    predicted_model_fault_indices_yaw,
    fault_indices_yaw,
    fault_indices_confidence_yaw,
    lstm_feats_yaw,
    zscore_yaw,
    baseline_center = baseline_means['Yaw'])

summary_pitch, triggered_pitch, triplex_time_pitch = prioritize_and_identify(
    "Pitch",
    predicted_model_fault_indices_pitch,
    fault_indices_pitch,
    fault_indices_confidence_pitch,
    lstm_feats_pitch,
    zscore_pitch,
    baseline_center = baseline_means['Pitch'])

summary_roll, triggered_roll, triplex_time_roll = prioritize_and_identify(
    "Roll",
    predicted_model_fault_indices_roll,
    fault_indices_roll,
    fault_indices_confidence_roll,
    lstm_feats_roll,
    zscore_roll,
    baseline_center = baseline_means['Roll'])

summary_yaw = filter_faults_by_interval(summary_yaw)
summary_pitch = filter_faults_by_interval(summary_pitch)
summary_roll = filter_faults_by_interval(summary_roll)

if triggered_yaw:
    triplex_times.append(triplex_time_yaw)
    triggered_axes.append("Yaw")
if triggered_pitch:
    triplex_times.append(triplex_time_pitch)
    triggered_axes.append("Pitch")
if triggered_roll:
    triplex_times.append(triplex_time_roll)
    triggered_axes.append("Roll")

triplex_start_time = min(triplex_times) if triplex_times else None

run_triplex_fault_logic(triplex_start_time, triggered_axes)


fault_labels_yaw = [label for _, label in summary_yaw]
times_yaw = [time for time, _ in summary_yaw]

fault_labels_pitch = [label for _, label in summary_pitch]
times_pitch = [time for time, _ in summary_pitch]

fault_labels_roll = [label for _, label in summary_roll]
times_roll = [time for time, _ in summary_roll]

first_detection_yaw = min(times_yaw) if times_yaw else np.inf
first_detection_pitch = min(times_pitch) if times_pitch else np.inf
first_detection_roll = min(times_roll) if times_roll else np.inf

# Only run triplex logic if any axis triggered
if triplex_times:
    triplex_start_time = min(triplex_times)
    run_triplex_fault_logic(triplex_start_time, triggered_axes)
else:
    print("No faults detected on any axis.")

fault_summary_yaw = main_process(
    lstm_feats_yaw,
    zscore_yaw,
    baseline_center=baseline_means['Yaw'],
    main_fault_indices = np.intersect1d(predicted_model_fault_indices_yaw,
                                        fault_indices_confidence_yaw),
    axis_name='Yaw'
)

fault_summary_pitch = main_process(
    lstm_feats_pitch,
    zscore_pitch,
    baseline_center=baseline_means['Pitch'],
    main_fault_indices = np.intersect1d(predicted_model_fault_indices_pitch,
                                        fault_indices_confidence_pitch),
    axis_name='Pitch'
)

fault_summary_roll = main_process(
    lstm_feats_roll,
    zscore_roll,
    baseline_center=baseline_means['Roll'],
    main_fault_indices = np.intersect1d(predicted_model_fault_indices_roll,
                                        fault_indices_confidence_roll),
    axis_name='Roll'
)


def plot_fault_detections(time_data, signal_data, mean_predictions, lower_bounds, upper_bounds,
                          joint_fault_indices_axis, fault_indices_zscore_axis, 
                          fault_indices_confidence_axis=None,
                          axis_name='unknown', train_end=1000, window_size=20, index=0):


    plt.figure(figsize=(12, 6))
    plt.xlim(0, 1500)
    plt.ylim(-10, 25)
    # IMU data
    plt.plot(time_data, signal_data, label=f"Data from IMU ({axis_name})", color='dimgray', alpha=0.6)

    plt.plot(range(train_end + window_size, train_end + window_size + len(mean_predictions)),
             mean_predictions, label=f'Predicted {axis_name}', color='red')
    plt.fill_between(range(train_end + window_size, train_end + window_size + len(mean_predictions)),
                     lower_bounds, upper_bounds, color='lightblue', alpha=0.5, label='99% Confidence Interval')

    last_fault_time_model = None
    for fault_idx in joint_fault_indices_axis:
        fault_time = noisy_imu_rate_original["Time"].iloc[train_end + fault_idx+ window_size-1]
        if last_fault_time_model is None or (fault_time - last_fault_time_model) >= 1:
            plt.axvline(x=fault_time, color='blue', linestyle='--', linewidth=1.0, alpha=0.5,
                        label='Combined Fault' if last_fault_time_model is None else None)
            last_fault_time_model = fault_time

    last_fault_time_zscore = None
    for fault_idx in fault_indices_zscore_axis:
        fault_time = noisy_imu_rate_original["Time"].iloc[train_end + fault_idx + window_size-1]
        if last_fault_time_zscore is None or (fault_time - last_fault_time_zscore) >= 1:
            plt.axvline(x=fault_time, color='green', linestyle='--', linewidth=1.0, alpha=0.7,
                        label='zscore Fault' if last_fault_time_zscore is None else None)
            last_fault_time_zscore = fault_time
    
    last_fault_time_confidence = None
    if fault_indices_confidence_axis is not None:
        for fault_idx in fault_indices_confidence_axis:
            fault_time = float(noisy_imu_rate_original["Time"].iloc[train_end + fault_idx+ window_size-1])
            if last_fault_time_confidence is None or (fault_time - last_fault_time_confidence) >= 10:
                plt.axvline(x=fault_time, color='orange', linestyle='--', linewidth=1.0, alpha=0.8,
                            label='confidence Fault' if last_fault_time_confidence is None else None)
                last_fault_time_confidence = fault_time


    
    plt.title(f"FDI of {axis_name} Rate", fontsize=24)
    plt.xlabel("Time Step", fontsize=20)
    plt.ylabel(f"{axis_name} Rate", fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=22)
    plt.legend(fontsize=21, loc='upper left')
    plt.grid()
    plt.tight_layout()
    plt.show()


for i, (axis_name, col_idx, model_faults, comp_faults, confidence_faults) in enumerate(zip(
    ["Yaw", "Pitch", "Roll"],
    [0, 1, 2],
    [predicted_model_fault_indices_yaw, predicted_model_fault_indices_pitch, predicted_model_fault_indices_roll],
    [fault_indices_yaw, fault_indices_pitch, fault_indices_roll],
    [fault_indices_confidence_yaw, fault_indices_confidence_pitch, fault_indices_confidence_roll]
)):
    plot_fault_detections(
        time_data=noisy_imu_rate_original["Time"],
        signal_data=noisy_imu_rate_original[axis_name],
        mean_predictions=mean_predictions_original[:, col_idx],
        lower_bounds=lower_bounds_original[:, col_idx],
        upper_bounds=upper_bounds_original[:, col_idx],
        joint_fault_indices_axis = np.intersect1d(model_faults, confidence_faults),
        fault_indices_zscore_axis=comp_faults,
        fault_indices_confidence_axis=confidence_faults,
        axis_name=axis_name,
        train_end=train_end,
        window_size=window_size,
        index=i
    )



plt.figure(figsize=(12, 6))
plt.xlim(0, 1500)

plt.plot(noisy_imu_rate_original["Time"], noisy_imu_rate_original["Yaw"], 
         label="Yaw Data from IMU", color='dimgray', alpha=0.6)
plt.plot(noisy_imu_rate_original["Time"], noisy_imu_rate_original["Pitch"], 
         label="Pitch Data from IMU", color='gray', alpha=0.6)
plt.plot(noisy_imu_rate_original["Time"], noisy_imu_rate_original["Roll"], 
         label="Roll Data from IMU", color='lightgray', alpha=0.6)

cmap = plt.cm.tab10
get_colour = lambda cid: cmap(cid % 10)

kmeans_yaw = KMeans(n_clusters=4, random_state=0).fit(lstm_feats_yaw)
clusters_yaw = kmeans_yaw.labels_

kmeans_pitch = KMeans(n_clusters=4, random_state=0).fit(lstm_feats_pitch)
clusters_pitch = kmeans_pitch.labels_

kmeans_roll = KMeans(n_clusters=4, random_state=0).fit(lstm_feats_roll)
clusters_roll = kmeans_roll.labels_

mean_pred_yaw = mean_predictions_original[:, 0]
mean_pred_pitch = mean_predictions_original[:, 1]
mean_pred_roll = mean_predictions_original[:, 2]

n_pts = min(len(clusters_yaw), len(mean_pred_yaw), len(mean_pred_pitch), len(mean_pred_roll))

seen_yaw = set()
seen_pitch = set()
seen_roll = set()

def plot_axis_feature_map(time_data, signal_data, axis_name,
                          time_offset, preds, clusters):
    cmap       = plt.cm.tab10
    seen_cids  = set()

    plt.figure(figsize=(12, 6))
    plt.xlim(0, 1500)
    plt.ylim(-10, 25)
    plt.plot(time_data, signal_data, label=f"Data from IMU ({axis_name})", color='dimgray', alpha=0.6)
    
    for i, (t, y, cid) in enumerate(zip(time_offset, preds, clusters)):
        label = None
        if cid not in seen_cids:
            label = f"{axis_name} Cluster {cid}"
            seen_cids.add(cid)

        plt.scatter(t, y,
                    color=cmap(cid % 10),
                    s=20,
                    label=label)
    
    plt.title(f"Fault Feature Map – {axis_name}", fontsize=24)
    plt.xlabel("Time Step", fontsize=20)
    plt.ylabel("Latent Feature", fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=22)
    plt.legend(fontsize=21, loc='upper left')
    plt.grid()
    plt.tight_layout()
    plt.show()
    plt.close()

time_axis = train_end + np.arange(len(mean_pred_yaw)) + window_size

plot_axis_feature_map(
    noisy_imu_rate_original["Time"],
    noisy_imu_rate_original["Yaw"],
    "Yaw",
    time_axis,
    mean_pred_yaw,
    clusters_yaw)

plot_axis_feature_map(
    noisy_imu_rate_original["Time"],
    noisy_imu_rate_original["Pitch"],
    "Pitch",
    time_axis,
    mean_pred_pitch,
    clusters_pitch)

plot_axis_feature_map(
    noisy_imu_rate_original["Time"],
    noisy_imu_rate_original["Roll"],
    "Roll",
    time_axis,
    mean_pred_roll,
    clusters_roll)

gc.collect()