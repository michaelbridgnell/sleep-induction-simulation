import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import simulator
from tvb.simulator.coupling import Linear
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models import WilsonCowan
from tvb.simulator.monitors import Raw
from tvb.datatypes.connectivity import Connectivity

# 1) Load connectivity
conn = Connectivity.from_file(
    "/Users/michaelbridgnell/Documents/tvb_data/tvb_data/connectivity/connectivity_80.zip"
)
conn.configure()
labels = conn.region_labels

# 2) Identify thalamus (nodes containing "TC")
thalamus_idx = [i for i, l in enumerate(labels) if "TC" in l]
thalamus_labels = [labels[i] for i in thalamus_idx]

# 3) Identify cortex (manual filter to exclude thalamus and other known subcortical nodes)
#    Inspect labels to refine this list if needed
exclude_subcortical_keywords = ["TC", "HC", "CC", "MM"]  # TC = thalamus, HC = hippocampus, CC = corpus callosum, MM = midbrain/other
cortex_idx = [
    i for i, l in enumerate(labels)
    if not any(tag in l for tag in exclude_subcortical_keywords)
]
cortex_labels = [labels[i] for i in cortex_idx]

print("Thalamus indices:", thalamus_idx, thalamus_labels)
print("Cortex indices (sample):", cortex_idx[:10], cortex_labels[:10])

# 4) Cut thalamo–cortical links
conn.weights[np.ix_(thalamus_idx, cortex_idx)] = 0.0
conn.weights[np.ix_(cortex_idx, thalamus_idx)] = 0.0

#Array values with relative weights between brain regions:
#corresponding regions linking thalamus to cortex are 
#

# 5) Run simulator
sim = simulator.Simulator(
    model=WilsonCowan(),
    connectivity=conn,
    coupling=Linear(a=np.array([0.00390625])),
    integrator=HeunDeterministic(dt=0.1),
    monitors=(Raw(),),
).configure()

(ts, data), = sim.run()

# 6) Simple visualization
fig, ax = plt.subplots(figsize=(12, 4))
# Plot first state variable for all regions
#Exclude Thalamus and cortex areas from all regions
for i in range(data.shape[2]):
    if i not in cortex_idx and thalamus_idx:
        ax.plot(ts, data[:, 0, i, 0], color = "Red", alpha = 0.8)
ax.plot([], [], color = "Red", label = "Other Regions")
#Plot thalamus and cortex regions
ax.plot(ts, data[:, 0, thalamus_idx, 0], color = "Green", alpha = 1.0)
ax.plot([], [], color = "Green", label = "Thalamus subregions")
ax.plot(ts, data[:, 0, cortex_idx, 0], color = "Black", alpha = 0.15)
ax.plot([], [], color = "Black", label = "Cortex subregions")
ax.set_title("Wilson-Cowan dynamics (thalamo–cortical links removed)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Activity")
ax.legend()
plt.show()
#Plot shows normalised excitatory population for 
#all brain regions in connectivity 80

#As can be seen  by the graph Activity(firing rate)
#Heun's method is used to progress individual raw neural
#activity from each brain region in connectivity 80 
#into a steady state determined by the Wilson-Cown model

