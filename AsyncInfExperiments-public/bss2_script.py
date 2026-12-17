# Job script for BSS-2 hardware runs of models 33 and 34

from pathlib import Path
import traceback
import numpy as np
import torch
from functools import partial
from dlens_vx_v3 import halco

import hxtorch
import hxtorch.snn as hxsnn
from hxtorch.snn.transforms.weight_transforms import linear_saturating

try:     # same import as in the Lab test
    from hxtorch.core.morphology import SingleCompartmentNeuron
except ImportError:
    from hxtorch.spiking.morphology import SingleCompartmentNeuron


def log(msg):      # progress written to a file
    with open(HERE / "execute_log.txt", "a") as f:
        f.write(msg + "\n")

def lower_hemi(first_col, size):
    """placement in the lower hemisphere, columns first_col to first_col+size-1 (as in yinyang)"""
    return list(
        halco.LogicalNeuronOnDLS(
            SingleCompartmentNeuron(1).compartments,
            halco.AtomicNeuronOnDLS(halco.NeuronRowOnDLS(1), halco.NeuronColumnOnDLS(nrn)))
        for nrn in range(first_col, first_col + size))

def one_syn(n_in, n_out, exp):
    return hxsnn.Synapse(in_features=n_in, out_features=n_out, experiment=exp,
                         transform=partial(linear_saturating, scale=weight_scale))

def one_lif(size, exp, placement=None):
    return hxsnn.LIF(size=size, experiment=exp, placement_constraint=placement, **lif_params)

def run_experiment(model_file, model_name, X, y):
    model = np.load(model_file)                                       # load the weights
 
    exp = hxsnn.Experiment(dt=1e-6, mock=False) # once per model
    syn1, lif1 = one_syn(128, 64, exp), one_lif(64, exp)   # upper hemisphere
    syn2, lif2 = one_syn(64, 64, exp),  one_lif(64, exp, lower_hemi(0, 64))
    syn3, lif3 = one_syn(64, 64, exp),  one_lif(64, exp, lower_hemi(64, 64))
    syn4, lif4 = one_syn(64, 20, exp),  one_lif(20, exp, lower_hemi(128, 20))

    syn1.weight.data = torch.tensor(model["w0"] * scale, dtype=torch.float32) # since .npz weights are of float64
    syn2.weight.data = torch.tensor(model["w1"] * scale, dtype=torch.float32)
    syn3.weight.data = torch.tensor(model["w2"] * scale, dtype=torch.float32)
    syn4.weight.data = torch.tensor(model["w3"] * scale, dtype=torch.float32)

    all_counts = []
    for start in range(0, len(y), batch_size):
        inputs = torch.tensor(X[start:start + batch_size], dtype=torch.float32).permute(1, 0, 2)
        with torch.no_grad():
            z1 = lif1(syn1(hxsnn.LIFObservables(spikes=inputs)))
            z2 = lif2(syn2(z1))
            z3 = lif3(syn3(z2))
            z4 = lif4(syn4(z3))
            hxsnn.run(exp, inputs.shape[0])
        all_counts.append(z4.spikes.sum(dim=0))  # spikes per sample and output neuron
        counts = torch.cat(all_counts)
        np.savez(HERE / f"hw_counts_{model_name}.npz", # saved after every batch
                 counts=counts.numpy(), y=y[:len(counts)])
        log(f"{model_name}: {len(counts)} of {len(y)} samples done")

    accuracy = (counts.argmax(dim=1) == torch.tensor(y)).float().mean().item()
    log(f"{model_name}: accuracy {accuracy:.4f}")

if __name__ == "__main__":
    try:

        HERE = Path(__file__).parent    # folder of this script

        weight_scale = 23.3131      # from get_weight_scaling (threshold 100, synapse_dac_bias 1000, i_synin_gm 800)
        scale = 10               # Roel units -> hxtorch units (use the factor your mock runs used)

        tau_mem = 10e-6
        tau_syn = 1e-6
        model_threshold, bss2_threshold = 0.3, 100
        model_leak, bss2_leak = 0., 80
        model_reset, bss2_reset = 0., 80

        n_samples = 1132        # half of the test set
        batch_size = 128

        lif_params = {
            "tau_mem": hxsnn.MixedHXModelParameter(tau_mem, tau_mem),
            "tau_syn": hxsnn.MixedHXModelParameter(tau_syn, tau_syn),
            "leak": hxsnn.MixedHXModelParameter(model_leak, bss2_leak),
            "reset": hxsnn.MixedHXModelParameter(model_reset, bss2_reset),
            "threshold": hxsnn.MixedHXModelParameter(model_threshold, bss2_threshold),
            "synapse_dac_bias": 1000,
            "i_synin_gm": 800,
            "refractory_time": 60e-9}


        shd_test = np.load(HERE / "z_alam_thesis_files" / "shd_test_128.npz")
        X = shd_test["X"][:n_samples]
        y = shd_test["y"][:n_samples]
        hxtorch.init_hardware()   # once for the whole job, as calibration in lab took abt 20min
        run_experiment(HERE / "z_alam_thesis_files" / "model33_weights.npz", "model33", X, y)
        run_experiment(HERE / "z_alam_thesis_files" / "model34_weights.npz", "model34", X, y)
        hxtorch.release_hardware()
        log("finished")
    except Exception:
        log(traceback.format_exc())   # error message ends up in the log