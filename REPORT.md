# PCB Inspector — تقرير التنفيذ

## 1) الحالة الحالية
المشروع كله اتبنى (نصيب الشخص 1 + نصيب الشخص 2) وشغّال محلياً بواجهة HTML/JS + FastAPI (بدون Streamlit).
**اللي لسه محتاج منك:** تدريب CNN/SimCLR على Colab (النوتبوك جاهز `colab_train.ipynb`)، وبعدها الـ Report والـ Slides. التفاصيل في آخر التقرير.

## 2) اللي اتعمل
| الجزء | الملف | الحالة |
|---|---|---|
| تحضير (Top-Hat/Bottom-Hat, Otsu, Opening/Closing) | `core/pipeline.py` | تم + متقاس |
| محاذاة ORB + RANSAC (مع حماية من Homography خاطئ) | `core/pipeline.py` | تم + متقاس |
| كشف العيوب الستة بقواعد Morphology + Distance Transform | `core/pipeline.py` | تم + متقاس |
| Skeleton / Pruning / endpoints / branches | `core/pipeline.py` | تم |
| بصمة مورفولوجية (21 خاصية: المساحة، Solidity، Hu Moments، تغيّر النهايات/التفرعات محلياً، عرض المسار، ...) | `core/pipeline.py` | تم |
| مصنّف البصمة (RandomForest) + إنذارات كاذبة = كلاس background + Few-shot | `train_morph.py` | تم + متقاس |
| CNN + SimCLR + Few-shot + Fusion | `colab_train.ipynb`, `core/cnn.py`, `core/classify.py` | **الكود جاهز، لسه ما اتشغلش** (يحتاج GPU) |
| تكبير منطقة العيب (أو اللوحة كلها) + مجسم 3D من **صورة واحدة**: Shape from Shading (Pentland) + Shape from Texture + Marching Cubes → تلوين (نحاس دهبي / لوحة خضرا / العيب متلوّن) → STL | `core/shape3d.py`, `core/mesh.py` | تم + متجرّب |
| الواجهة: Inspect (مع اختيار المصنّف) / 3D View تفاعلي (Three.js) + تحميل STL / Morphology Lab / Metrics (مقارنة + Few-shot + Ablation) | `frontend/index.html` | تم |
| Ablation | `ablation.py` | تم |

## 3) النتائج الحقيقية (DeepPCB، 500 زوج اختبار)
**الكشف** (العيب يعتبر مكتشف لو IoU > 0.33، مع القواعد فقط): Precision 52.7% / Recall 94.6% / F1 67.7%
**خطأ إعادة الإسقاط بعد RANSAC:** 3.37px ← 0.98px

**التصنيف: Morphology (قواعد) مقابل بصمة + RF** (Precision/Recall/F1 = كشف + نوع صح معاً)
| الطريقة | دقة النوع | Precision | Recall | F1 |
|---|---|---|---|---|
| Rules (Morphology) | 59.5% | 31.4% | 56.3% | 40.3% |
| Morphology fingerprint + RF | 83.2% | 80.1% | 78.7% | 79.4% |
*(سطور CNN/SimCLR/Fusion بتظهر بعد تشغيل نوتبوك Colab)*

**F1 لكل نوع عيب:**
| النوع | قواعد فقط | بصمة + RF | Precision (RF) | Recall (RF) |
|---|---|---|---|---|
| open | 42.3% | 80.6% | 82.2% | 79.1% |
| short | 58.1% | 75.7% | 77.9% | 73.6% |
| mousebite | 71.2% | 76.8% | 73.2% | 80.7% |
| spur | 39.1% | 80.8% | 85.8% | 76.4% |
| pin-hole | 10.0% | 82.5% | 80.0% | 85.1% |
| spurious copper | 12.5% | 80.4% | 84.3% | 76.8% |

**Few-shot للبصمة + RF (دقة النوع):** 5 أمثلة = 64.3% · 10 = 76.0% · 50 = 79.3%

**Ablation** (الكشف بالقواعد، أول 60 زوج اختبار فقط):
| الإعداد | Precision | Recall | F1 |
|---|---|---|---|
| Full pipeline | 74.8% | 91.7% | 82.4% |
| - Top-Hat/Bottom-Hat | 77.0% | 89.1% | 82.6% |
| - Opening/Closing cleanup | 77.4% | 88.8% | 82.7% |
| - Alignment (ORB+RANSAC) | 70.8% | 89.3% | 79.0% |
| - Difference opening | 19.1% | 79.2% | 30.7% |
| - Area filter (min_area=12) | 11.4% | 83.7% | 20.1% |

## 3b) الـ 3D: Shape from Shading + Shape from Texture
- **التكبير:** القص حوالين العيب (أو اللوحة كلها) وتكبيره ×3/×4/×6 بـ Bicubic، والقناع بـ Bilinear ثم Threshold.
- **Shape from Shading:** طريقة Pentland الخطية (سطح Lambertian، اتجاه إضاءة معروف) بتحل المعادلة في مجال Fourier مع تنظيم (Regularization) علشان تطلّع relief من سطوع الصورة. الإشارة (محدب/مقعّر) بتتظبط بمقارنتها بالقناع، لأن الـ SfS من صورة واحدة فيه غموض Convex/Concave.
- **Shape from Texture:** حجم الـ texel (عرض المسار/الوسادة، من الـ Distance Transform) بيتغير مع الميل، فبنعمل Fit لـ log(حجم الـ texel) على مستوى، وبنحسب اتجاه الميل. بنقيس **R²** علشان نعرف لو الميل حقيقي ولا مجرد اختلاف تصميم المسارات. على لوحات DeepPCB (مسطّحة) الـ R² بيطلع ضعيف، فالنتيجة بتقول "flat board" ومش بنرسم ميل وهمي.
- **Hybrid (الافتراضي):** 60% قناع النحاس (بارز) + 30% relief الـ SfS + مستوى الميل من الـ Texture. لوحدهم الـ SfS من صورة واحدة مش كفاية (الـ albedo بيلخبط)، فالدمج هو اللي بيدّي شكل ثلاثي الأبعاد مقنع.
- **الألوان:** النحاس دهبي، اللوحة خضرا، ومنطقة العيب متلوّنة بلون نوعه. القيد الصريح: ده مجسم 2.5D مستنتج من صورة واحدة، مش قياس حقيقي للعمق.

## 4) قراءة النتائج بصراحة
- المصنّف المورفولوجي (RF) على البصمة رفع الـ F1 الكلي من 40.3% إلى 79.4% لأنه بيحذف الإنذارات الكاذبة وبيصحّح النوع (خصوصاً pin-hole وspurious copper اللي القواعد كانت ضعيفة فيهم).
- الـ Ablation: **الفلترة (فتح الفرق + حد أدنى للمساحة) هي أهم وحدة بفارق كبير**، والمحاذاة بتحسّن F1 بشكل واضح، أما **Top-Hat/Bottom-Hat وOpening/Closing ما فرقوش على DeepPCB** (النتيجة تساوي أو أحسن شوية من غيرهم) لأن صور DeepPCB نضيفة وإضاءتها شبه موحدة. لازم تقولي كده صراحة في المناقشة، وتقولي إن أثرهم متوقع يظهر أكتر على صور PKU الأقل نظافة.
- الـ Ablation اتقاس على 60 زوج بس (علشان الوقت على CPU)، فالفروق الصغيرة (أقل من 1%) مش دليل قوي.
- أرقام الـ Training المحلية استخدمت **800 من 1000 زوج** trainval (قيود الوقت). نوتبوك Colab بيستخدم الـ 1000 كاملين.
- مفيش أرقام CNN/SimCLR لسه، فماتكتبيش أرقام ليهم قبل تشغيل النوتبوك.

## 5) القيود (للـ Report)
المجسم 2.5D (سطح بارتفاع) مش 3D كامل، وارتفاعات النحاس مبالغ فيها للعرض. جزء من عيوب DeepPCB مضاف صناعياً. الجودة تعتمد على الـ Thresholding، والصور المتحاذية أصلاً بتقلل أثر المحاذاة.

## 6) اللي فاضل عليكي
1. **ارفعي الكود الجديد على GitHub** (`git add .` ← `git commit` ← `git push`).
2. **شغّلي `colab_train.ipynb` على Colab** (T4 GPU، Run all، حوالي 20–40 دقيقة). هينزّل `cnn.pt` و`classification_metrics.json`.
3. حطي `cnn.pt` في فولدر `models/` وبدّلي ملف `results/classification_metrics.json` بالملف اللي نزل، وجرّبي الواجهة في وضع CNN وFusion. (محتاجة `pip install torch` على جهازك علشان الـ CNN، وهو اختياري.)
4. **الـ Report والـ Slides**: استخدمي جداول القسم 3 بعد تحديثها بأرقام CNN/SimCLR/Fusion.
5. **المذاكرة**: ابدئي بـ `core/pipeline.py` ثم `core/classify.py` ثم `core/mesh.py`.
