# Easy English · ايزي انجلش

تطبيق ويب يعلّم الأطفال من 4 إلى 11 سنة أسماء الأشياء من حولهم بالإنجليزي. يوجّه الطفل الكاميرا نحو أي غرض، فيظهر اسمه مع جملة قصيرة مثل «This is a mug!» ويسمعها بصوت واضح.

**[جرّب التطبيق](https://faisalbinjahlan.github.io/misk-samsung/)**، يعمل في متصفح الجوال أو الكمبيوتر بدون تثبيت أو تسجيل.

مشروع ضمن برنامج **Samsung Innovation Campus** للذكاء الاصطناعي، بالشراكة بين مسك وسامسونج. مستودع الفريق الأصلي: [AGGNEST/misk](https://github.com/AGGNEST/misk).

## طريقة الاستخدام

1. افتح الرابط واضغط «ابدأ التجربة»، ثم «شغّل الكاميرا».
2. ضع الغرض داخل المربع واضغط «ماهذا؟». ويمكن اختيار «بالمايك» ليسأل الطفل بصوته: «وش هذا؟» أو «what is this?».
3. تظهر الكلمة والجملة وتُنطق. زر السماعة يعيد النطق، وزر «أكثر» يعرض مثالين إضافيين مع ترجمتهما.

يعرف التطبيق 941 كلمة مختارة للأطفال. إذا لم يكن واثقًا من الغرض، يطلب تقريبه بدل أن يخمّن.

## لأولياء الأمور

- **الخصوصية:** الصور والصوت لا تخرج من الجهاز. كل المعالجة داخل المتصفح، ولا يوجد خادم يستقبل أي شيء.
- **السجل:** يحفظ التطبيق آخر 30 تجربة على الجهاز نفسه (الكلمة وصورة مصغّرة) ليراجعها الطفل. تمسحه من «السجل» ثم «مسح السجل».
- **حجم التحميل:** أول زيارة تحمّل نموذج التعرّف (نحو 14 ميغابايت) ونموذج السؤال بالصوت (نحو 58 ميغابايت). تُحفظ في المتصفح، فلا تُحمَّل مرة ثانية.
- **الدقة:** التعرّف قد يخطئ أحيانًا، وتتحسن النتيجة إذا كان الغرض قريبًا وواضحًا في وسط المربع.

---

## للمطوّرين

### التشغيل على الكمبيوتر

شغّل `Start.cmd`، أو من الطرفية داخل المجلد:

```powershell
python -m http.server 3000 --bind 127.0.0.1
```

ثم افتح http://localhost:3000. الكاميرا تحتاج `localhost` أو HTTPS، لذلك لا يعمل التطبيق إذا فُتح الملف مباشرة من المجلد.

### التجربة على الجوال أثناء التطوير

للتجربة العادية يكفي رابط الموقع. أما لتجربة نسختك المحلية على الجوال:

1. في VS Code افتح تبويب **Ports**، واختر **Forward a Port** وأدخل `3000`.
2. اترك **Port Visibility** على **Private**، وافتح عنوان HTTPS في متصفح الجوال بعد تسجيل الدخول بحساب GitHub نفسه.
3. أوقف مشاركة البورت بعد الانتهاء.

التفاصيل في [دليل VS Code](https://code.visualstudio.com/docs/debugtest/port-forwarding).

### كيف يعمل

| المرحلة | التفاصيل |
|---|---|
| التحميل المسبق | بعد اكتمال `index.html` يبدأ `preload.js` بتحميل النموذجين معًا إلى Cache Storage، وتقرأ صفحة الكاميرا منها. يتوقف إذا كان «توفير البيانات» مفعّلًا أو الاتصال 2G. |
| اللقطة | يُقص مربع 256×256 من وسط الكاميرا. |
| التعرّف | يشغّل Web Worker مُشفّر الصور في MobileCLIP‑S0 (ONNX بدقة int8 عبر onnxruntime-web)، ويقارن الناتج بفهرس نصي جاهز لـ 941 كلمة (cosine similarity). |
| القرار | تُعرض الكلمة صاحبة أعلى نتيجة. إذا كانت أقل من 0.21 يطلب التطبيق تقريب الغرض. |
| النطق | Web Speech API بسرعة أبطأ قليلًا ونبرة أعلى، مع تفضيل أصوات مثل Jenny وAria وSamantha إن وُجدت. |
| السؤال بالصوت | Silero VAD يلتقط العبارات القصيرة، وMoonshine Tiny (عربي وإنجليزي) يحوّلها إلى نص على الجهاز. يلتقط الصورة فقط عند سماع السؤال، ويتجاهل الكلام الطويل. |

الكلمات مقسّمة على ثلاثة مستويات:

| المستوى | العمر | عدد الكلمات |
|---|---|---|
| 1 | 4–6 | 567 |
| 2 | 7–9 | 323 |
| 3 | 10–11 | 51 |

ملفات النموذج مضغوطة بـ gzip ومقسّمة على أجزاء لا تتجاوز 512 كيلوبايت، ليكون التحميل خفيفًا على الجوال ويُستأنف إذا انقطع.

### وضع المقارنة

افتح `app.html?debug` لتظهر قائمة النماذج وتُطبع قياسات كل تجربة في Console. الطفل لا يرى هذه القائمة.

| النموذج | المجلد |
|---|---|
| MobileCLIP‑S0 (الافتراضي) | `vendor/expanded-lite/` |
| MobileCLIP‑S0 مدرّب إضافيًا على 200 كلمة | `vendor/mobileclip-wise/` |
| CLIP ViT‑B/32 (نحو 89 ميغابايت) | `vendor/clip-vit-base-patch32/` |
| SigLIP Base | `vendor/siglip/`، والأجزاء الكبيرة على [Hugging Face](https://huggingface.co/datasets/AGGNEST/siglip) |

### تعديل قائمة الكلمات

الكلمات في [tools/kids-words.txt](tools/kids-words.txt)، وطريقة اختيارها في [data/vocabulary/DATA.md](data/vocabulary/DATA.md). أضف الكلمة تحت المستوى المناسب ثم أعد بناء الفهرس:

```powershell
python tools/build_index.py <مجلد فيه text_model.onnx و tokenizer.json>
```

ملفا مُشفّر النصوص من [Xenova/mobileclip_s0](https://huggingface.co/Xenova/mobileclip_s0)، ويحتاج السكربت numpy وonnxruntime وtokenizers. أضف جمل الكلمة الجديدة في [kids-sentences.json](kids-sentences.json)، وإلا يكوّن التطبيق جملة بسيطة تلقائيًا.

### هيكل الملفات

```text
index.html, landing.css    صفحة التعريف
preload.js                 التحميل المسبق للنماذج
app.html, styles.css       صفحة الكاميرا
app.js                     الكاميرا والتعرّف والنطق والسجل
speech-input.js            السؤال بالصوت
*-worker.js                تشغيل النماذج في الخلفية
kids-sentences.json        الجمل والترجمات
vendor/                    النماذج ومكتبة ONNX Runtime
tools/                     سكربتات بناء الفهارس
```

## الرخص والشكر

نسخة `vendor/expanded-lite` نموذج مشتق (Model Derivative) من MobileCLIP‑S0، لم يُعَد تدريبه ولم تتغير بنيته. التعديلات: تحويل أوزان مُشفّر الصور إلى int8، وضغط الملفات وتقسيمها، وبناء فهرس الكلمات من مُشفّر النصوص (متوسط عشر صيغ وصفية لكل كلمة). هذا المشروع غير مرتبط بـ Apple ولا تؤيده Apple.

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

- [MobileCLIP‑S0 ONNX](https://huggingface.co/Xenova/mobileclip_s0) · [ترخيص النموذج](https://github.com/apple-aiml-research/ml-mobileclip/blob/main/LICENSE_MODELS)
- [ONNX Runtime](https://onnxruntime.ai/): رخصة MIT (`vendor/expanded-lite/ONNXRuntime-LICENSE`).
- **Powered by Moonshine AI** ([moonshine.ai](https://moonshine.ai)): نموذج العربي مرخّص للاستخدام البحثي وغير التجاري.
- [Silero VAD](https://github.com/snakers4/silero-vad): رخصة MIT (`vendor/vad/Silero-VAD-LICENSE`).
- صور التدريب الإضافي لنسخة `mobileclip-wise` من Open Images V7 (رخصة CC BY 2.0).
