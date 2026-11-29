import os
import re
import torch
from datasets import load_dataset
from tqdm import tqdm
import meta

def get_tinystories():
    if os.path.exists("tinystories.pt"):
        storyTokens = torch.load("tinystories.pt", weights_only=True)
    else:
        dataset = load_dataset("roneneldan/TinyStories", split="train[:200000]")
        all_tokens = []
        for item in tqdm(dataset, desc="Tokenizing TinyStories"):
            all_tokens.extend(meta.tokenizer.encode(item["text"]))
            all_tokens.append(meta.tokenizer.eos_token_id)
        storyTokens = torch.tensor(all_tokens, dtype=torch.long)
        torch.save(storyTokens, "tinystories.pt")
    
    return storyTokens

def wikitext_detokenize(s):
    """Undo WikiText's tokenization artifacts (' , ' / ' @-@ ' / '( x )') so the model learns normal spacing."""
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = s.replace(" : ", ": ").replace(" ; ", "; ").replace(" . ", ". ").replace(" ! ", "! ").replace(" ? ", "? ")
    s = s.replace(" , ", ", ")
    s = re.sub(r" '(s|t|m|re|ve|ll|d)\b", r"'\1", s)  # WikiText writes "don 't", "it 's"
    s = s.replace(" .\n", ".\n").replace(" ,\n", ",\n")
    s = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", s)
    s = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", s)
    s = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', s)
    s = s.replace("= = = =", "====").replace("= = =", "===").replace("= =", "==")
    return s

def get_wikitext():
    """WikiText-103 (~120M GPT-2 tokens), one <eos> between articles, cached as int32."""
    if os.path.exists("wikitext.pt"):
        return torch.load("wikitext.pt", weights_only=True)

    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")

    # Lines like " = Title = " (single '=') start a new article; group lines into articles
    articles, current = [], []
    for line in tqdm(dataset["text"], desc="Grouping WikiText articles"):
        s = line.strip()
        if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
            if "".join(current).strip():
                articles.append(wikitext_detokenize("".join(current)))
            current = []
        current.append(line)
    if current and "".join(current).strip():
        articles.append(wikitext_detokenize("".join(current)))

    chunks = []
    batch = 1000
    for i in tqdm(range(0, len(articles), batch), desc="Tokenizing WikiText"):
        for ids in meta.tokenizer(articles[i:i + batch], verbose=False)["input_ids"]:
            ids.append(meta.tokenizer.eos_token_id)
            chunks.append(torch.tensor(ids, dtype=torch.int32))

    tokens = torch.cat(chunks)
    torch.save(tokens, "wikitext.pt")
    return tokens

def split_code_and_docstring(code, docstring=""):
    """Remove the inline triple-quoted docstring from a function body so we can place the
    English explanation right after <|endcode|> without duplicating it."""
    code = code.strip()
    doc = (docstring or "").strip()
    # Remove the first triple-quoted docstring right after 'def ...:'
    clean_code = re.sub(
        r'(def\s+[^\n]+:[ \t]*\n)(?:[ \t]*[rRuUbBfF]*(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')[ \t]*\n?)',
        r"\1",
        code,
        count=1,
    ).strip()
    # Keep only the prose part of the docstring (drop Sphinx/javadoc ':param', '@param', 'Args:' clutter)
    if doc:
        prose_lines = []
        for line in doc.splitlines():
            s = line.strip()
            if s.startswith((":param", ":type", ":return", ":rtype", "@param", "@return", "Parameters", "Returns", "Args:", "Returns:", "Raises:")):
                break
            prose_lines.append(s)
        doc = " ".join(l for l in prose_lines if l).strip()
    return clean_code, doc

def get_python_code():
    """CodeSearchNet Python (~410k standalone functions), formatted as:
    <|code|>\\ndef ...\\n<|endcode|>\\nExplanation: {docstring}<|endoftext|>"""
    if os.path.exists("python_code.pt"):
        return torch.load("python_code.pt", weights_only=True)

    dataset = load_dataset("Nan-Do/code-search-net-python", split="train")
    funcs = []
    for code, doc in tqdm(zip(dataset["code"], dataset["docstring"]), total=len(dataset), desc="Formatting Python pretrain"):
        if not code or not code.strip():
            continue
        clean_code, clean_doc = split_code_and_docstring(code, doc)
        if clean_doc:
            funcs.append(f"<|code|>\n{clean_code}\n<|endcode|>\nExplanation: {clean_doc}")
        else:
            funcs.append(f"<|code|>\n{clean_code}\n<|endcode|>")

    chunks = []
    batch = 1000
    for i in tqdm(range(0, len(funcs), batch), desc="Tokenizing Python code"):
        for ids in meta.tokenizer(funcs[i:i + batch], verbose=False)["input_ids"]:
            ids.append(meta.tokenizer.eos_token_id)
            chunks.append(torch.tensor(ids, dtype=torch.int32))

    tokens = torch.cat(chunks)
    torch.save(tokens, "python_code.pt")
    return tokens

def get_pretrain_mix(tinystories_tokens=20_000_000, python_tokens=40_000_000):
    """General English (WikiText-103) + TinyStories (simple grammar) + Python functions (CodeSearchNet).
    Concatenation is enough: the DataLoader shuffles the windows."""
    wiki = get_wikitext()
    stories = get_tinystories()[:tinystories_tokens].to(torch.int32)
    python_code = get_python_code()[:python_tokens].to(torch.int32)
    return torch.cat([wiki, stories, python_code])

def wrap_code_blocks(text, is_raw_code=False):
    """Convert markdown ```...``` fences (or raw code answers) into <|code|>...<|endcode|>."""
    text = re.sub(r"```[a-zA-Z0-9_+-]*\n(.*?)```", r"<|code|>\n\1<|endcode|>", text, flags=re.DOTALL)
    if is_raw_code and "<|code|>" not in text:
        text = f"<|code|>\n{text}\n<|endcode|>"
    return text

def build_qa_examples(pairs, desc):
    """Turn (question, answer) pairs into fixed-length X/y tensors with the question masked out."""
    inputs, targets = [], []

    for question, answer in tqdm(pairs, desc=desc):
        # 1. Format Question and Answer with special tokens
        q_text = f"<|question|>{question}\n<|answer|>"
        a_text = f" {answer}"

        q_ids = meta.tokenizer.encode(q_text)
        a_ids = meta.tokenizer.encode(a_text) + [meta.tokenizer.eos_token_id]

        full = q_ids + a_ids
        if len(full) > meta.seq_len + 1:
            continue  # skip examples longer than seq_len

        # 2. Shift by 1 to create X and y
        x = full[:-1]
        y = full[1:]

        # 3. Mask the Question part in y with -100 (only grade the Answer!)
        q_mask_len = len(q_ids) - 1
        y[:q_mask_len] = [-100] * q_mask_len

        # 4. Pad X with <|pad|> and y with -100 up to seq_len
        pad_len = meta.seq_len - len(x)
        x = x + [meta.tokenizer.pad_token_id] * pad_len
        y = y + [-100] * pad_len

        inputs.append(x)
        targets.append(y)

    return {
        "inputs": torch.tensor(inputs, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
    }

def get_alpacaQA():
    if os.path.exists("alpaca.pt"):
        return torch.load("alpaca.pt", weights_only=True)

    dataset = load_dataset("tatsu-lab/alpaca", split="train")
    # skip examples with an extra "input" field: our prompt format has no place for it
    pairs = [(item["instruction"].strip(), wrap_code_blocks(item["output"].strip()))
             for item in dataset if not item["input"]]
    qa_data = build_qa_examples(pairs, "Tokenizing Alpaca")
    torch.save(qa_data, "alpaca.pt")
    return qa_data

def get_dollyQA():
    """Databricks Dolly-15k: human-written answers (Alpaca's were generated by GPT-3)."""
    if os.path.exists("dolly.pt"):
        return torch.load("dolly.pt", weights_only=True)

    dataset = load_dataset("databricks/databricks-dolly-15k", split="train")
    # like Alpaca, skip examples that need a context passage (reading comprehension, summarization)
    pairs = [(item["instruction"].strip(), wrap_code_blocks(item["response"].strip()))
             for item in dataset if not item["context"].strip()]
    qa_data = build_qa_examples(pairs, "Tokenizing Dolly")
    torch.save(qa_data, "dolly.pt")
    return qa_data

def get_pythonQA():
    """Python coding + explanation SFT mix:
    1. iamtarun/python_code_instructions_18k_alpaca (direct Python code generation)
    2. Nan-Do/code-search-net-python (write function + explain what it does, and explain existing code)"""
    if os.path.exists("python_qa.pt"):
        return torch.load("python_qa.pt", weights_only=True)

    pairs = []

    # 1. Direct Python instruction -> <|code|>...<|endcode|> (and explanations when present)
    alpaca_py = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    for item in alpaca_py:
        if not item["input"].strip():
            pairs.append((
                item["instruction"].strip(),
                wrap_code_blocks(item["output"].strip(), is_raw_code=True),
            ))

    # 2. Code + English explanation pairs from CodeSearchNet (take first 25,000 clean functions)
    csn = load_dataset("Nan-Do/code-search-net-python", split="train[:25000]")
    for code, doc in zip(csn["code"], csn["docstring"]):
        if not code or not doc:
            continue
        clean_code, clean_doc = split_code_and_docstring(code, doc)
        # Skip if docstring is too short/cryptic or code is huge
        if len(clean_doc) < 20 or len(clean_code) > 600:
            continue
        summary = clean_doc.split(". ")[0].rstrip(".")
        if not summary:
            continue  # docstring has no usable first sentence (e.g. starts with ". ")
        # Pattern A: Ask for Python function + explanation
        pairs.append((
            f"Write a Python function to {summary[0].lower() + summary[1:]} and explain what it does.",
            f"<|code|>\n{clean_code}\n<|endcode|>\nExplanation: {clean_doc}",
        ))

    qa_data = build_qa_examples(pairs, "Tokenizing Python QA")
    torch.save(qa_data, "python_qa.pt")
    return qa_data

def get_sft_mix():
    """Alpaca + Dolly + Python QA in one dataset for supervised fine-tuning (shuffled by the DataLoader)."""
    alpaca, dolly, python_qa = get_alpacaQA(), get_dollyQA(), get_pythonQA()
    print(f"SFT examples: {len(alpaca['inputs']):,} Alpaca + {len(dolly['inputs']):,} Dolly + {len(python_qa['inputs']):,} Python QA")
    return {
        "inputs":  torch.cat([alpaca["inputs"], dolly["inputs"], python_qa["inputs"]]),
        "targets": torch.cat([alpaca["targets"], dolly["targets"], python_qa["targets"]]),
    }
