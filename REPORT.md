# PCB Inspector — تقرير الشخص الأول (Person 1)

## 1) تقسيم الشغل (50/50)
| الشخص 1 (تم) | الشخص 2 (المتبقي) |
|---|---|
| تحضير الداتا (DeepPCB) | تصنيف العيوب: CNN + SimCLR + Few-shot (5/10/50) |
| Top-Hat/Bottom-Hat + Otsu + Opening/Closing | دمج البصمة المورفولوجية مع Deep (Fusion) |
| المحاذاة: ORB + RANSAC Homography | إعادة بناء 2.5D: Heightmap → Marching Cubes → Smoothing/Decimation → STL |
| كشف العيوب الستة بقواعد Morphology | تاب **3D View** (مجسم تفاعلي + تلوين العيوب + زرار STL) |
| Skeleton / Pruning / Distance Transform | تاب **Metrics** للتصنيف + Confusion Matrix |
| الـ API (FastAPI) + تاب **Inspect** + تاب **Morphology Lab** | الـ Ablation (إزالة كل وحدة وقياس الأثر) |
| تقييم الكشف (IoU > 0.33) + خطأ المحاذاة | ربط كل ده في Report وSlides (مشترك) |

## 2) اللي اتعمل فعلاً
**الهيكل:** `core/pipeline.py` (المنطق) ← `api.py` (FastAPI) ← `frontend/index.html` (واجهة HTML/JS بدون Streamlit) + `eval_detection.py`.

1. **التحضير:** تسوية الإضاءة بـ Top-Hat/Bottom-Hat، Otsu، Opening/Closing، وتصحيح اتجاه النحاس تلقائياً.
2. **المحاذاة:** ORB + BFMatcher + RANSAC. بتتطبق بس لو قللت خطأ إعادة الإسقاط فعلاً (حماية من Homography خاطئ).
3. **الكشف:** XOR بين اللوحة السليمة والمتفحصة ← Connected Components ← قواعد لكل نوع:
   - **Short / Spur / Spurious copper:** نحاس زيادة، والنوع حسب عدد المسارات الأصلية اللي لمسها (2+ / 1 / 0).
   - **Pin-hole:** نحاس ناقص محاط بالنحاس بالكامل.
   - **Open / Mousebite:** نحاس ناقص، والتفرقة بمقارنة حجم العيب بعرض المسار من الـ Distance Transform.
   - كل عيب بيطلع معاه (area, solidity, bbox) جاهزة لبصمة الشخص 2.
4. **Skeleton:** Skeletonize + Pruning + عدد النهايات والتفرعات.
5. **الواجهة:** تاب Inspect (صورة بصناديق ملونة + جدول + حالة الفحص + 4 صور تحليل: Original/Processed/Difference/Skeleton)، تاب Morphology Lab (10 عمليات × 3 أشكال Structuring Element × Slider للحجم بنتيجة لحظية)، تاب Metrics (يقرأ النتائج الحقيقية). تاب 3D فيه Placeholder للشخص 2.
6. **الـ API:** `POST /api/inspect`، `GET /api/sample/{i}`، `POST /api/lab`، `GET /api/metrics`.

## 3) النتائج الحقيقية (DeepPCB، كل الـ 500 زوج اختبار)
| المقياس | القيمة |
|---|---|
| **كشف العيب (بغض النظر عن النوع)** | Precision 52.7% / **Recall 94.6%** / F1 67.7% |
| كشف + نوع صحيح (class-aware) | Precision 31.4% / Recall 56.3% / F1 40.3% |
| خطأ إعادة الإسقاط (RANSAC) | 3.37px ← **0.98px** |

| النوع | Precision | Recall | F1 |
|---|---|---|---|
| open | 28.9 | 78.9 | 42.3 |
| short | 47.4 | 74.9 | 58.1 |
| mousebite | 77.9 | 65.5 | **71.2** |
| spur | 25.7 | 81.6 | 39.1 |
| pin-hole | 9.4 | 10.6 | 10.0 |
| spurious copper | 11.7 | 13.4 | 12.5 |

*(الأرقام اللي في صورة التصور 98.7% وغيرها كانت شكل مقترح فقط، دي الأرقام الفعلية.)*

## 4) قراءة النتائج بصراحة
- **الكشف قوي في الـ Recall (94.6%)** يعني تقريباً مفيش عيب بيفوت، لكن **الـ Precision 52.7%** لأن الفرق بين الصورتين بيطلع ضوضاء (اختلاف إضاءة/حواف) بتتحسب عيوب. ده قرار مقصود في الـ pipeline الكلاسيكي: أي مرشح ضعيف يتفلتر بعدين.
- **التفرقة بين الأنواع هي النقطة الضعيفة**، خصوصاً pin-hole وspurious copper (حوالي 10%). القواعد البسيطة (عدد المسارات اللي لمسها العيب، أو هل هو محاط بنحاس) مش كفاية لأن العيوب دي صغيرة وشكلها متقارب. **ده بالظبط الدور المنطقي للـ CNN/SimCLR والـ Fusion عند الشخص 2**، وبيدي مقارنة "Morphology مقابل Deep" حقيقية في الـ Report بدل نتيجة مصطنعة.
- الحد الأدنى للمساحة (`min_area=30`) اتختار بـ Sweep على 50 زوج (12/20/30/45)، وبيعدل في الـ API.
- ملاحظة: صور DeepPCB متحاذية أصلاً تقريباً، فتأثير RANSAC هنا محدود وبيظهر أكتر على صور PKU.

## 5) تشغيل المشروع
```
pip install -r requirements.txt
git clone https://github.com/tangsanli5201/DeepPCB.git
uvicorn api:app --reload          # افتح http://127.0.0.1:8000
python eval_detection.py DeepPCB/PCBData      # يحدّث results/detection_metrics.json
```

## 6) الخطوة الجاية للشخص الثاني (بالترتيب)
1. **تدريب مصنف على patches:** اقطع patch حوالين كل `bbox` من `core.pipeline.inspect()` (الـ Ground Truth للتدريب من `train` split) وجرّب CNN صغير ثم SimCLR + Linear probe، مع Few-shot (5/10/50). الهدف الأساسي: رفع pin-hole وspurious copper وopen/spur.
2. **بصمة مورفولوجية:** المساحة والـ solidity موجودين جاهزين في كل detection، ضيف Hu Moments وعدد النهايات/التفرعات (الدالة `skeleton()` موجودة)، وقارن بالـ CNN ثم اعمل Fusion.
3. **فلترة الـ False Positives:** المصنف نفسه يضيف كلاس "no defect" (يرفع الـ Precision من 52.7%).
4. **الـ 2.5D:** من `images['processed']` اعمل Heightmap (نحاس = ارتفاع، لوحة = 0) ← Marching Cubes ← trimesh/PyVista ← تلوين مواضع `defects` ← تصدير STL. ضيف `POST /api/mesh` في `api.py` (مكانه معلّم) وعبّي تاب 3D View في `frontend/index.html`.
5. **الـ Ablation:** شغّل `eval_detection.py` مع تعطيل كل وحدة (Top-Hat / المحاذاة / Opening / `min_area`) وسجّل الفرق.
6. اربط نتايج التصنيف في تاب Metrics (يقرأ JSON من `results/`) واكتبوا الـ Report والـ Slides سوا.
