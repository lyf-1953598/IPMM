import streamlit as st
import torch
from src.utils import config  # 假设你有 config.py
from src.utils.data.loader import prepare_data_seq
from main import make_model
from src.models.IAMM.model import get_input_from_batch  # 你可能需要调整这些工具函数的路径
import os
from torch.nn.utils.rnn import pad_sequence
from src.utils.bfpredictor.trait_model import Model

# streamlit run streamlit_chat.py
def batchify(context_history, vocab):
    # context_history: List[str], 每句话一项
    # 我们只处理输入部分，不做target

    input_txt = [utt.strip().split() for utt in context_history]  # 分词
    input_ids = []
    input_ext_ids = []
    oov_list = []

    for utt in input_txt:
        ids = []
        ext_ids = []
        oovs = []
        for word in utt:
            word_id = vocab.word2index.get(word, vocab.UNK_idx)
            ids.append(word_id)
            if word_id == vocab.UNK_idx:
                if word not in oovs:
                    oovs.append(word)
                ext_ids.append(len(vocab.word2index) + oovs.index(word))
            else:
                ext_ids.append(word_id)
        input_ids.append(torch.tensor(ids, dtype=torch.long))
        input_ext_ids.append(torch.tensor(ext_ids, dtype=torch.long))
        oov_list.append(oovs)

    # padding
    input_batch = pad_sequence(input_ids, batch_first=True, padding_value=vocab.PAD_idx)
    input_ext_batch = pad_sequence(input_ext_ids, batch_first=True, padding_value=vocab.PAD_idx)
    input_mask = (input_batch != vocab.PAD_idx).long()

    # 模拟其他必要字段（空即可）
    batch = {
        "input_txt": input_txt,
        "input_batch": input_batch.to(config.device),
        "input_ext_batch": input_ext_batch.to(config.device),
        "input_mask": input_mask.to(config.device),
        "target_txt": [[""]],  # 生成时不用
        "program_txt": [["neutral"]],  # 模拟情绪标签
        "extra_zeros": (
            torch.zeros((1, len(oov_list[0]))).to(config.device)
            if len(oov_list[0]) > 0
            else None
        ),
        "oov_list": oov_list
    }

    return batch


# 初始化模型及数据
@st.cache_resource
def load_model_and_data():
    config.model = "iamm"
    config.test = True
    config.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config.model_path = "save/test/IAMM_17599_33.8831_0.5637"  # 替换为你自己的路径
    config.batch_size = 1

    train_set, dev_set, test_set, vocab, dec_num = prepare_data_seq(batch_size=1)
    model = make_model(vocab, dec_num)
    model.eval()
    return model, vocab


def generate_response(model, vocab, context_history, max_dec_step=30):
    # 将用户输入转化为模型 batch（简化版本）
    # 你需要根据你的数据构造方式封装 batchify 函数，模拟一条对话的 batch
    batch = batchify(context_history, vocab)

    sents = model.decoder_greedy_batch(batch, max_dec_step=max_dec_step)
    return sents[0][0]  # 取第一条句子的内容


# Streamlit UI
st.set_page_config(page_title="IAMM 多轮对话系统", layout="wide")
st.title("💬 IAMM 情绪对话生成")

# 加载模型
model, vocab = load_model_and_data()

# 会话状态保存历史
if "dialog_history" not in st.session_state:
    st.session_state.dialog_history = []

st.markdown("请输入对话内容，IAMM将生成响应：")
user_input = st.text_input("你：", "")

if st.button("发送") and user_input.strip() != "":
    st.session_state.dialog_history.append({"speaker": "user", "text": user_input})

    # 提取历史对话作为 context
    context = [turn["text"] for turn in st.session_state.dialog_history if turn["speaker"] == "user"]

    with st.spinner("模型生成中..."):
        response = generate_response(model, vocab, context)

    st.session_state.dialog_history.append({"speaker": "model", "text": response})

# 展示历史对话
if st.session_state.dialog_history:
    st.subheader("对话历史")
    for turn in st.session_state.dialog_history:
        role = "🧑 你" if turn["speaker"] == "user" else "🤖 IAMM"
        st.markdown(f"**{role}**：{turn['text']}")

if st.button("清除对话"):
    st.session_state.dialog_history = []
