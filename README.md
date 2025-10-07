# IPPM: An Iterative Personality Profiling Model for Empathetic Response Generation

## Background and Motivation

Empathetic response generation is essential for enabling conversational agents to interact with users in an emotionally attuned manner, which is especially critical in sensitive domains such as mental health support and personalized education. Although personality is recognized as a fundamental factor shaping emotional appraisal and expression in some psychological theories, current empathetic systems tend to overlook its role as a context-sensitive internal mechanism. To bridge this gap, we propose an Iterative Personality Profiling Model (IPPM) that maintains both global static knowledge and local evolving representations, capturing the dynamic interplay of user traits throughout dialogue turns. Specifically, our model constructs a dialogue-relevant memory by modeling latent personality cues hidden in user utterances, which are iteratively refined under the guidance of global contextual constraints. By integrating these evolving personality profiles with external commonsense knowledge, IPPM achieves more accurate emotion prediction and generates responses that are both contextually coherent and emotionally aligned. Extensive experiments on widely used benchmarks demonstrate that IPPM outperforms state-of-the-art baselines, with advantages in sustaining empathetic engagement over extended conversations.

## Installation and Usage

To use **IPMM**, follow the steps below for installation and setup:

### Prerequisites
Make sure you have the following installed:
- Python 3.8+
- PyTorch (with CUDA support for GPU acceleration)
- Other dependencies are listed in the `requirements.txt` file.

### Installation
Clone the repository and install the required packages:

```bash
git clone https://github.com/yourusername/IPMM.git
cd IPMM
pip install -r requirements.txt
```

### Dataset
GloVe pretrained https://nlp.stanford.edu/projects/glove/

Personality Related Work And Checkpoints
https://github.com/jkwieser/personality-prediction-from-text/tree/master

### CheckPoints

https://drive.google.com/file/d/1ih6JwaLID1MtFPzvMKJ7lruXq54MZMed/view?usp=drive_link

### Training

To train the model, use the following command sample:

```
out_file=ipmm.log 
nohup python main.py --model ipmm --cuda --device_id 0 --pointer_gen --word_topk 5 --ctx_topk 15 --cs_topk 5 > $out_file 2>&1 &
```


### Testing

To test the model on a new dataset, use the following command sample:

```
out_file=ipmm_test.log 
python main.py --model ipmm --test --test_model_name <YOUR_NAME> --cuda --device_id 0 --pointer_gen --batch_size 32 --word_topk 5 --ctx_topk 15 --cs_topk 5 --hgnn_hidden 300 --hgnn_out 50
```


### Pretrained Model

Pretrained models are available in the `checkpoints/` folder. You can directly use the pretrained model for inference or further fine-tuning on your own data.