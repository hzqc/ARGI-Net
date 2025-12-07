import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
import pandas as pd
from tqdm import tqdm
class CTRPMLayer(nn.Module):
    def __init__(self, input_dim, rule_n):
        super(CTRPMLayer, self).__init__()
        self.input_dim = input_dim
        self.rule_n = rule_n
        self.center = nn.Parameter(torch.randn(rule_n, input_dim))
        self.sigma = nn.Parameter(torch.ones(rule_n, input_dim))
        self.linear = nn.Linear(rule_n, 1)

    def forward(self, x):
        x = x.unsqueeze(1).expand(-1, self.rule_n, -1)
        center = self.center.unsqueeze(0).expand(x.size(0), -1, -1)
        sigma = self.sigma.unsqueeze(0).expand(x.size(0), -1, -1)
        mu = torch.exp(-0.5 * ((x - center) / sigma) ** 2)
        firing_strength = torch.prod(mu, dim=2)
        out = self.linear(firing_strength)
        return out

    def export_membership_params(self):
        params = []
        centers = self.center.detach().cpu().numpy()
        sigmas = self.sigma.detach().cpu().numpy()
        for i in range(self.rule_n):
            params.append({
                "center": centers[i].tolist(),
                "width": sigmas[i].tolist()
            })
        return params


def plot_all_membership_functions(membership_params, feature_ranges=None, num_points=200):
    input_dim = len(membership_params[0]['center'])
    if feature_ranges is None:
        feature_ranges = [(-2, 2)] * input_dim

    for feature_idx in range(input_dim):
        plot_membership_functions(membership_params, feature_idx, feature_ranges[feature_idx], num_points)


def plot_membership_functions(membership_params, feature_index=0, feature_range=(-2, 2), num_points=200):
    x = np.linspace(feature_range[0], feature_range[1], num_points)
    plt.figure(figsize=(6, 4))
    for i, params in enumerate(membership_params):
        center = params['center'][feature_index]
        width = params['width'][feature_index]
        mu = np.exp(-0.5 * ((x - center) / width) ** 2)
        plt.plot(x, mu, label=f'Rule {i+1}')
    plt.title(f"Membership functions for feature {feature_index}")
    plt.xlabel("Feature Value")
    plt.ylabel("Membership Degree")
    plt.legend()
    plt.show()


def compute_rule_activation(features, membership_params):
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    activations = []
    for params in membership_params:
        rule_mu = 1.0
        for f_idx in range(len(features)):
            center = params['center'][f_idx]
            width = params['width'][f_idx]
            mu = np.exp(-0.5 * ((features[f_idx] - center) / width) ** 2)
            rule_mu *= mu
        activations.append(rule_mu)
    return activations


def plot_rule_activations(activations):
    plt.figure(figsize=(6, 4))
    plt.bar(range(len(activations)), activations)
    plt.title("Rule Activations for Current Sample")
    plt.xlabel("Rule Index")
    plt.ylabel("Activation Strength")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=str, nargs="?", default=None)
    parser.add_argument("--input_dim", type=int, default=1000)
    parser.add_argument("--rule_n", type=int, default=15)
    args = parser.parse_args()

    fuzzy_layer = CTRPMLayer(input_dim=args.input_dim, rule_n=args.rule_n)

    if args.model_path is not None:
        state_dict = torch.load(args.model_path, map_location="cpu")

        fuzzy_state_dict = {k.replace("fuzzy_layer.", ""): v
                            for k, v in state_dict.items() if "fuzzy_layer" in k}

        fuzzy_layer.load_state_dict(fuzzy_state_dict, strict=False)
        print(f"loading model: {args.model_path}")
    else:
        print("no model")

    membership_params = fuzzy_layer.export_membership_params()



    save_dir = "./explain3_fig"
    os.makedirs(save_dir, exist_ok=True)

    data_path = "cmb_data/apple_jc.csv"
    samples = pd.read_csv(data_path, header=None).values

    avg_act = np.mean([compute_rule_activation(s, membership_params)for s in tqdm(samples, desc="Computing avg activation")], axis=0)

    plt.figure(figsize=(6, 3))
    x = np.arange(1, args.rule_n + 1)
    plt.bar(x, avg_act, color='steelblue')
    plt.yscale('log')
    plt.xlabel("Rule Index")
    plt.ylabel("Average Activation")
    plt.title("Average Activation Strength per Rule (stable grasp)")
    plt.xticks(x)
    plt.yticks([])
    plt.tight_layout()
    print("avg_act=",avg_act)
    plt.savefig(os.path.join(save_dir, "avg_rule_act_all.png"), dpi=150)
    plt.close()

    print(f"✅{os.path.abspath(save_dir)}")

