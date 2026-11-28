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

> Space-র ফাইলগুলো রিপোতে আছে: `hf_space/` (README-কার্ড + ব্যানার
> ছবি + Dockerfile)। বিল্ডে প্রথমবার ~৫–৮ মিনিট লাগে (ফ্রি CPU)।

### ধাপ ১ — একবার: অ্যাকাউন্ট + টোকেন (২ মিনিট)
১. <https://huggingface.co> → ফ্রি সাইনআপ (নাম মনে রাখুন —
   username লাগবে)।
২. <https://huggingface.co/settings/tokens> → **New token** →
   নাম যেকোনো → পারমিশন **Write** → **Create** → টোকেন কপি করুন
   (শুধু একবার; কারো দেবেন না)।

### ধাপ ২ — এক সেল: Space তৈরি + সব আপলোড (Colab)

ফোনে Colab খুলে **একটাই সেলে** পেস্ট করে ▶ (Drive mount সেল আগে
চালানো থাকলে ভালো; না থাকলে এই সেলেই মাউন্ট হয়ে যায়):

```python
# এক সেলে HF Space: তৈরি + কোড/ব্যানার আপলোড + Drive থেকে ওয়েট
import os, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "huggingface_hub"], check=True)
from huggingface_hub import HfApi, login

TOKEN = input("HF টোকেন পেস্ট করুন (ধাপ ১-এর): ").strip()
login(TOKEN)
USERNAME = input("HF username লিখুন: ").strip()
REPO = f"{USERNAME}/oqzhevi-chat"

api = HfApi()
api.create_repo(REPO, repo_type="space", space_sdk="docker",
                exist_ok=True)

# ১) Space-এর ফাইল (hf_space/* কোডের রুটে)
os.chdir("/content/OQZHEVI")     # আগের সেলে clone করা থাকলে
for src, dst in [("hf_space/README.md", "README.md"),
                 ("hf_space/Dockerfile", "Dockerfile"),
                 ("hf_space/.dockerignore", ".dockerignore"),
                 ("hf_space/banner.png", "banner.png")]:
    api.upload_file(path_or_fileobj=src, path_in_repo=dst,
                    repo_id=REPO, repo_type="space")
    print("uploaded:", dst)

# ২) আপনার প্রশিক্ষিত ওয়েট Drive থেকে সরাসরি (≈২১ MB)
ckpt = "/content/drive/MyDrive/oqzhevi_checkpoints/checkpoint_latest.pt"
assert os.path.isfile(ckpt), "Drive mount সেল চালান"
api.upload_file(path_or_fileobj=ckpt, path_in_repo="checkpoint_latest.pt",
                repo_id=REPO, repo_type="space")
print("uploaded: checkpoint_latest.pt (step 5000)")

print("✅ Space তৈরি! বিল্ড ~৫–৮ মিনিট লাগবে, তারপর ফোনে খুলুন:")
print("📱", f"https://{REPO.replace('/', '-')}.hf.space")
```

**প্রথম বার** Space পাতায় (লিংক খুলে) **Building… → Running** হতে
দেখুন; হয়ে গেলে চ্যাট চালু — স্থায়ী, ফোনে সরাসরি খোলে। ওয়েট
আপলোড না করলেও Space চলবে — শুধু `MODEL NOT TRAINED YET` দেখাবে
(সেটাই সৎ আচরণ)।

---

## সমস্যা হলে
- **"MODEL NOT TRAINED YET"** → Drive mount সেল চালান (পথ A-তে চেকপয়েন্ট
  পাথ সঠিক কিনা দেখুন)।
- **লিংক খালি/বন্ধ** → Colab runtime শেষ হয়েছে → ধাপ ১ আবার চালান।
- উত্তর এলোমেলো → স্বাভাবিক (ছোট প্রায়োগিক মডেল); প্রতিটি উত্তরের নিচে
  `model_status · step · seed` লেবেল থাকেই।
