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

## পথ B — স্থায়ী লিংক (ফ্রি Hugging Face Space, একবার signup)

১. <https://huggingface.co> — ফ্রি অ্যাকাউন্ট খুলুন।
২. নতুন Space খুলুন: **New Space → SDK: Docker** (অথবা আমার প্রস্তুত
   ফাইল দিয়ে — পরবর্তী ধাপে আমি Space-র জন্য ফাইলগুলো যোগ করব)।
৩. চেকপয়েন্ট (≈২১ MB) Space-এ আপলোড → `OQZHEVI_CHECKPOINT` সেট করুন।
৪. পাওয়া যাবে `https://<নাম>.hf.space` — স্থায়ী, ফোনে খোলা যায়।

> পথ B-র বিস্তারিত ধাপ আমি Phase-9 রিপোর্টের পর দেব (আপনার ইচ্ছে থাকলে)।

---

## সমস্যা হলে
- **"MODEL NOT TRAINED YET"** → Drive mount সেল চালান (পথ A-তে চেকপয়েন্ট
  পাথ সঠিক কিনা দেখুন)।
- **লিংক খালি/বন্ধ** → Colab runtime শেষ হয়েছে → ধাপ ১ আবার চালান।
- উত্তর এলোমেলো → স্বাভাবিক (ছোট প্রায়োগিক মডেল); প্রতিটি উত্তরের নিচে
  `model_status · step · seed` লেবেল থাকেই।
