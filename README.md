# deproteo-protein-design-llm-diffusion

DeProteo: A Modular Framework for Protein Design Using Large Language Models and Diffusion Models

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Abstract

DeProteo is an interactive platform that leverages large language models (LLMs) and diffusion-based generative models to assist in protein design. It allows users to generate novel protein sequences and structures, evaluate them against design metrics, and visualize protein interfaces. Our framework combines LLM-based sequence design, RFdiffusion structure generation, and automated evaluation pipelines to streamline protein engineering. DeProteo is intended for computational biologists, bioinformaticians, and protein engineers aiming to accelerate protein design and validation.  

**Key Features** 

- LLM-driven protein sequence generation  
- RFdiffusion-based structure modeling  
- Interface evaluation metrics including chain contacts, secondary structure, and residue interactions  
- Modular pipeline for sequence-to-structure design  
- Easy integration with existing protein datasets and PDB files
  
## Installation

To set up DeProteo, clone this repository and install the required dependencies:

```bash
# Clone the repository
git clone https://github.com/yourusername/deproteo-protein-design-llm-diffusion.git
cd deproteo-protein-design-llm-diffusion
````

# Install Python Dependencies
```python
pip install numpy matplotlib pymol parse_pdb get_ca
````

## Usage

## Quick Start

A basic usage example with DeProteo is straightforward. Users simply launch the Gradio interface for the LLM—currently via the terminal—and provide a valid design prompt. Once the prompt is submitted, the process is fully automated: DeProteo will handle sequence generation, structure prediction, and evaluation, producing downloadable output files for downstream use.

```python
import os, time, subprocess, re

# Ensure output folder exists
os.makedirs("/content/outputs", exist_ok=True)

# Start the Gradio app in the background and log its output
p = subprocess.Popen(
    ["python", "-u", "llm.py"],
    stdout=open("llm.log", "w"),
    stderr=subprocess.STDOUT,
)

# (Optional) Print the public Gradio URL once it appears in the log
for _ in range(120):
    if os.path.exists("llm.log"):
        txt = open("llm.log").read()
        m = re.search(r"https?://[^\s]*gradio.live", txt)
        if m:
            print("Gradio URL:", m.group(0))
            break
    time.sleep(1)

# Wait until the LLM saves the configuration file
json_path = "/content/outputs/latest_config.json"
print("Waiting for", json_path)
while not os.path.exists(json_path):
    time.sleep(1)

# Automatically run downstream steps
load_parameters_and_produce_2D(json_path)
produce_3d(json_path)

```

## Contribute

Contributions are welcome! If you'd like to contribute, please open an issue or submit a pull request. See the [contribution guidelines](CONTRIBUTING.md) for more information.

## Support

If you have any issues or need help, please open an [issue](https://github.com/hackbio-ca/demo-project/issues) or contact the project maintainers.

## License

This project is licensed under the [MIT License](LICENSE).

## References

We built DeProteo using and extending workflows from:

- [RFdiffusion GitHub](https://github.com/RosettaCommons/RFdiffusion) – Core diffusion-based protein structure generation tools.  
- [ColabDesign RFdiffusion Colab Notebook](https://colab.research.google.com/github/sokrypton/ColabDesign/blob/v1.1.1/rf/examples/diffusion.ipynb) – Interactive Colab workflow for sequence-to-structure design.

