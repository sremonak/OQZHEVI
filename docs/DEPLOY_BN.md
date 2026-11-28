# OQZHEVI ওয়েব অ্যাপ — চালানোর নির্দেশনা (Android-friendly, এক সেল = এক ধাপ)

ফেজ ৯-এর চ্যাট পাতা ফোনের ব্রাউজারে চালানো যায়। **কোনো পেইড রিসোর্স নেই।**
দুটো পথের যেকোনো একটা বেছে নিন:

---

## পথ A — সাময়িক লিংক (কোনো signup লাগে না, Colab)

> লিংকটা Colab runtime শেষ হলে বন্ধ হয়ে যায় — দাঁড়ানো সময় চলবে।

### ধাপ ১ (একটাই সেল — পেস্ট ▶):

```python
# OQZHEVI ওয়েব চ্যাট + পাবলিক লিংক (Colab)
import os, re, subprocess, sys, time, urllib.request

os.chdir("/content/OQZHEVI")     # আগের সেলে clone করা থাকতে হবে

# 1) নতুন কোড এনে নিন
subprocess.run(["git", "fetch", "origin"], check=True)
subprocess.run(["git", "reset", "--hard", "origin/main"], check=True)

# 1.5) ওয়েব-সার্ভারের লাইব্রেরি (ফ্রি pip; একই সেলে ইনস্টল হয়ে যায়)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "fastapi", "uvicorn[standard]", "httpx"], check=True)

# 2) ওয়েব সার্ভার চালু (আপনার Drive-এর প্রশিক্ষিত মডেল দিয়е)
ckpt = "/content/drive/MyDrive/oqzhevi_checkpoints/checkpoint_latest.pt"
env = dict(os.environ, OQZHEVI_CHECKPOINT=ckpt)
subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app",
                  "--host", "0.0.0.0", "--port", "8000"], env=env)

# 3) ফোনে খোলার জন্য পাবলিক লিংক (ফ্রি, signup নেই)
urllib.request.urlretrieve(
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
    "/content/cloudflared")
os.chmod("/content/cloudflared", 0o755)
tun = subprocess.Popen(["/content/cloudflared", "tunnel", "--url",
                        "http://localhost:8000"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True)
url = ""
for _ in range(40):
    line = tun.stdout.readline()
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line or "")
    if m:
        url = m.group(0); break
print("📱 ফোনে এই লিংকে খুলুন:", url or "(লিংক পাওয়া যায়নি — সেলটি আবার চালান)")
print("server: http://localhost:8000 (Colab-এও দেখা যায়)")
```

**হলে কী দেখবেন:** `📱 ফোনে এই লিংকে খুলুন: https://….trycloudflare.com`
→ ব্রাউজারে খুলুন → উপরে সবুজ ✅ model ready (step 5000) → নিচে প্রশ্ন লিখে
**পাঠান ▶**।

---

## পথ B — মডেলটা Hugging Face-এ রাখা (ফ্রি Model repo) + চ্যাট Colab-এ

> ⚠️ **সৎ সংশোধনী (2026-11-28):** HF-এর নতুন নিয়ম অনুযায়ী **Docker/Gradio
> Space চালাতে PRO (পেইড) লাগে** — API দিল `402 Payment Required`।
> আমাদের নীতি: **কোনো পেইড রিসোর্স নেই** → Space ব্যবহার করব না।
> `hf_space/` কিট রাখা আছে (ভবিষ্যতে PRO থাকলে এক সেলেই চালু হবে)।

### যা ফ্রি পাওয়া যায় (দুটো অংশ)

**অংশ ১ — মডেল ফাইল HF-এ (স্থায়ী, সম্পূর্ণ ফ্রি):**
HF-এর **Model repo** তৈরি ফ্রি। নিচের এক-সেলে আপনার ৫০০০-ধাপের
ওয়েট + সৎ কার্ড যাবে → লিংক থাকবে `huggingface.co/<username>/oqzhevi-5000`।

**অংশ ২ — চ্যাট (স্থায়ী নয়, কিন্তু ফ্রি):** ওয়েব-চ্যাট চালাতে হলে
**পথ A** (Colab + ফ্রি টানেল) — runtime চলার পর্যন্ত। স্থায়ী চ্যাট-হোস্ট
কোনো ফ্রি পথ নেই (সবটাই এখন পেইড/প্রো) — সেটাই সৎ অবস্থা।

### অংশ ১-এর এক সেল (Colab, ফোনেও চলে)

```python
# ফ্রি: আপনার ৫০০০-ধাপের মডেল Hugging Face Model repo-তে
import os, subprocess, sys
if not os.path.isdir("/content/OQZHEVI"):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/sremonak/OQZHEVI.git",
                    "/content/OQZHEVI"], check=True)
os.chdir("/content/OQZHEVI")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "huggingface_hub"], check=True)
from google.colab import drive
drive.mount("/content/drive")
from huggingface_hub import HfApi, login

login(input("🔑 HF write-token পেস্ট করুন: ").strip())
USERNAME = input("👤 HF username লিখুন: ").strip()
REPO = f"{USERNAME}/oqzhevi-5000"
api = HfApi()
api.create_repo(REPO, repo_type="model", exist_ok=True)

# ওয়েট (≈৬৪ MB) — Drive থেকে সরাসরি
ckpt = "/content/drive/MyDrive/oqzhevi_checkpoints/checkpoint_latest.pt"
assert os.path.isfile(ckpt), "❌ checkpoint নেই — Drive mount দেখুন"
api.upload_file(path_or_fileobj=ckpt, path_in_repo="checkpoint_latest.pt",
                repo_id=REPO, repo_type="model")
print("⬆️ checkpoint_latest.pt (step 5000)")

# সৎ মডেল-কার্ড
card = """---
license: mit
tags: [oqzhevi, bengali, experimental]
---
# OQZHEVI 5000-step checkpoint
Own-corpus experimental LM, 5,310,720 params.
model_status=trained_to_schedule_completion (step 5000).
Held-out: test loss 4.1829 / ppl 65.56; bn 12.11 (4096 tokens,
indicative); en 92.82 (237,824 tokens). NOT a benchmark.
No third-party model involved; output can be incoherent.
Docs: github.com/sremonak/OQZHEVI (docs/LIMITATIONS.md).
"""
api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                repo_id=REPO, repo_type="model")
print("✅ শেষ! স্থায়ী লিংক (ফ্রি):")
print("📦 https://huggingface.co/" + REPO)
```

**চ্যাট দরকার হলে:** উপরের **পথ A**-র এক-সেলটি চালান →
`https://….trycloudflare.com` লিংক পাবেন (Colab চলার পর্যন্ত)।

---

## সমস্যা হলে
- **"MODEL NOT TRAINED YET"** → Drive mount সেল চালান (পথ A-তে চেকপয়েন্ট
  পাথ সঠিক কিনা দেখুন)।
- **লিংক খালি/বন্ধ** → Colab runtime শেষ হয়েছে → ধাপ ১ আবার চালান।
- উত্তর এলোমেলো → স্বাভাবিক (ছোট প্রায়োগিক মডেল); প্রতিটি উত্তরের নিচে
  `model_status · step · seed` লেবেল থাকেই।
