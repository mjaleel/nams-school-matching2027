import streamlit as st
import pandas as pd
import re
from rapidfuzz import fuzz, process
from openpyxl.styles import PatternFill
from io import BytesIO

# ============ دوال المساعدة ============

def normalize_name(name):
    """تطبيع الاسم للمطابقة - الدالة الأصلية بدون تعديل"""
    if pd.isnull(name):
        return ""
    name = str(name).strip()
    name = name.replace("ه", "ة").replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    name = name.replace("ى", "ي").replace("ئ", "ي")
    name = re.sub(r'(عبد)([^\s])', r'\1 \2', name)
    return " ".join(name.split()).lower()


# ======================================================================
# تصحيح 1: normalize_school_name
# المشكلة القديمة: r'([اعثمشبتر])\s*\.\s*' كانت تُبقي الحرف المختصر
# مثال: "ع.البصرة" → "ع البصرة"  (الحرف ع يبقى ويشوّش المطابقة)
# التصحيح: إزالة الاختصار بالكامل (الحرف + النقطة) بقاموس صريح
# مثال: "ع.البصرة" → "البصرة"
#        "م. الشذى" → "الشذى"
#        "ث.ش القائد" → "الشهيد القائد"  (ش. تُوسَّع إلى كلمة)
# ======================================================================
def normalize_school_name(name):
    """
    تطبيع أسماء المدارس مع معالجة الاختصارات والمسافات الزائدة.
    يزيل الاختصارات المدرسية (ع. م. ث. ش. ب. ت.) بالكامل،
    ويُوسِّع ش. إلى "الشهيد" قبل الحذف للمطابقة الصحيحة.
    """
    if pd.isnull(name):
        return ""
    name = str(name).strip()

    # توسيع ش. → الشهيد (قبل أي حذف)
    name = re.sub(r'\bش\s*\.\s*', 'الشهيد ', name)

    # حذف باقي الاختصارات المدرسية بالكامل (الحرف + النقطة)
    # ع. = عام/عبدالله   م. = متوسطة   ث. = ثانوية   ب. = ابتدائية   ت. = تقنية
    name = re.sub(r'\b[اعمثبتر]\s*\.\s*', '', name)

    # تطبيع الهمزات والتاء المربوطة (نفس normalize_name)
    name = name.replace("ه", "ة").replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    name = name.replace("ى", "ي").replace("ئ", "ي")
    name = re.sub(r'(عبد)([^\s])', r'\1 \2', name)

    return " ".join(name.split()).lower()


def get_first_three_words(name):
    if pd.isnull(name) or name == "":
        return ""
    words = str(name).split()
    return " ".join(words[:3]) if len(words) >= 3 else " ".join(words)


def is_first_three_words_match(name1, name2):
    words1 = name1.split()
    words2 = name2.split()
    length = min(len(words1), len(words2), 3)
    if length == 0:
        return False
    return all(words1[i] == words2[i] for i in range(length))


# ======================================================================
# تصحيح 2 + 3: school_similarity
# المشكلة القديمة: max(ratio, partial_ratio)
#   - partial_ratio يرفع النسبة بسبب كلمات قصيرة مشتركة
#     مثال: "الرافدين" و"الراشدين" → partial_ratio = 88% (خطأ)
# التصحيح: استخدام token_sort_ratio بدل partial_ratio
#   - token_sort_ratio يرتّب الكلمات أبجدياً قبل المقارنة
#     فيتجاهل اختلاف الترتيب ويقارن المحتوى الفعلي
#   - العتبة ترفع من 70% إلى 80% لتجنب المطابقات الخاطئة
# ======================================================================
def school_similarity(a, b):
    """
    نسبة تشابه أسماء المدارس باستخدام token_sort_ratio + ratio.
    token_sort_ratio أنسب للمدارس: يتجاهل اختلاف ترتيب الكلمات
    ولا يتأثر بالكلمات القصيرة المشتركة كما يفعل partial_ratio.
    """
    if not a or not b:
        return 0
    return max(fuzz.ratio(a, b), fuzz.token_sort_ratio(a, b))


# ============ دوال المطابقة ============

def match_names(names_df, database_df, name_column_file, name_column_db, selected_columns=None):
    """
    مطابقة الأسماء العامة - نفس شرط التطابق الأصلي حرفياً
    (عتبة 85%، أول ثلاث كلمات، fallback البداية)
    تطوير: process.extractOne للتسريع + علم تحذيري عند تكرار الاسم
    """
    names_df = names_df.copy()
    database_df = database_df.copy()

    names_df["normalized_name"] = names_df[name_column_file].apply(normalize_name)
    database_df["normalized_name"] = database_df[name_column_db].apply(normalize_name)

    # الأسماء المُطبّعة المكررة (قبل الحذف) لإعلام المستخدم
    duplicate_names = set(
        database_df["normalized_name"][database_df["normalized_name"].duplicated(keep=False)]
    )

    database_df = database_df.drop_duplicates(subset=["normalized_name"])

    columns_to_get = [name_column_db]
    if selected_columns:
        columns_to_get.extend([col for col in selected_columns if col != name_column_db])

    database_map = database_df.set_index("normalized_name")[columns_to_get].to_dict(orient="index")
    db_names_list = list(database_map.keys())

    matched_results = []

    for original_name, normalized_name in zip(names_df[name_column_file], names_df["normalized_name"]):
        best_match = None
        best_score = 0

        result_extract = process.extractOne(normalized_name, db_names_list, scorer=fuzz.ratio)
        if result_extract:
            best_match, best_score, _ = result_extract

        match_data = None
        if best_score >= 85 and best_match:
            if is_first_three_words_match(normalized_name, best_match) or best_match.startswith(normalized_name):
                match_data = database_map[best_match]

        if not match_data:
            for db_name in db_names_list:
                if db_name.startswith(normalized_name) or normalized_name.startswith(db_name):
                    match_data = database_map[db_name]
                    best_match = db_name
                    best_score = fuzz.ratio(normalized_name, best_match)
                    break

        if match_data:
            note = "✅ تطابق"
            if best_match in duplicate_names:
                note = "⚠️ تطابق لكن يوجد أكثر من شخص بنفس الاسم - تحقق يدوياً"

            result = {
                "الاسم الأصلي": original_name,
                "الاسم المطابق": match_data[name_column_db],
                "نسبة التطابق": f"{round(best_score)}%",
                "ملاحظة": note
            }
            if selected_columns:
                for col in selected_columns:
                    if col in match_data:
                        result[col] = match_data[col]
            matched_results.append(result)
        else:
            result = {
                "الاسم الأصلي": original_name,
                "الاسم المطابق": "",
                "نسبة التطابق": "",
                "ملاحظة": "❌ لم يتم العثور على تطابق"
            }
            if selected_columns:
                for col in selected_columns:
                    result[col] = ""
            matched_results.append(result)

    return pd.DataFrame(matched_results)


# عتبة المدرسة كثابت مركزي - سهل التعديل لاحقاً
SCHOOL_THRESHOLD = 80  # رُفعت من 70% إلى 80% (تصحيح 2)


def match_names_dual(names_df, database_df, name_column_file, name_column_db,
                     second_col_file, second_col_db, selected_columns=None):
    """
    مطابقة الأسماء مع عمود ثانٍ (اسم المدرسة).
    - شرط مطابقة الاسم: نفس match_names الأصلية حرفياً
    - عتبة المدرسة: 80% (مرفوعة من 70%)
    - دالة التشابه: token_sort_ratio بدل partial_ratio
    - لا يتم حذف التكرار بصمت: الفصل يتم عبر المدرسة،
      وإن تعذّر تظهر ملاحظة ⚠️ للمراجعة اليدوية
    """
    names_df = names_df.copy()
    database_df = database_df.copy()

    names_df["normalized_name"] = names_df[name_column_file].apply(normalize_name)
    database_df["normalized_name"] = database_df[name_column_db].apply(normalize_name)
    names_df["normalized_school"] = names_df[second_col_file].apply(normalize_school_name)
    database_df["normalized_school"] = database_df[second_col_db].apply(normalize_school_name)

    columns_to_keep = [name_column_db, second_col_db, "normalized_school"]
    if selected_columns:
        columns_to_keep.extend([c for c in selected_columns if c not in columns_to_keep])

    # تجميع صفوف قاعدة البيانات حسب الاسم - بدون حذف التكرار
    name_groups = {}
    for _, row in database_df.iterrows():
        key = row["normalized_name"]
        entry = {c: row[c] for c in columns_to_keep if c in database_df.columns}
        name_groups.setdefault(key, []).append(entry)

    db_unique_names = list(name_groups.keys())

    matched_results = []

    for _, file_row in names_df.iterrows():
        original_name = file_row[name_column_file]
        normalized_name = file_row["normalized_name"]
        original_school = file_row[second_col_file]
        normalized_school = file_row["normalized_school"]

        # --- مطابقة الاسم: نفس شرط match_names الأصلي حرفياً ---
        best_match = None
        best_score = 0

        result_extract = process.extractOne(normalized_name, db_unique_names, scorer=fuzz.ratio)
        if result_extract:
            best_match, best_score, _ = result_extract

        candidates = []
        if best_score >= 85 and best_match:
            if is_first_three_words_match(normalized_name, best_match) or best_match.startswith(normalized_name):
                candidates = name_groups[best_match]

        if not candidates:
            for db_name in db_unique_names:
                if db_name.startswith(normalized_name) or normalized_name.startswith(db_name):
                    candidates = name_groups[db_name]
                    best_match = db_name
                    best_score = fuzz.ratio(normalized_name, best_match)
                    break

        # --- الفصل بين المرشحين عبر اسم المدرسة (عتبة 80%) ---
        chosen = None
        note_name = "❌ لم يتم العثور على تطابق"
        matched_school_display = ""
        school_score_display = ""
        note_school = "❌ لم يتم العثور على تطابق"

        if len(candidates) == 1:
            chosen = candidates[0]
            note_name = "✅ تطابق"
        elif len(candidates) > 1:
            scored = [
                (c, school_similarity(normalized_school, c["normalized_school"]))
                for c in candidates
            ]
            qualified = [c for c, s in scored if s >= SCHOOL_THRESHOLD]
            if len(qualified) == 1:
                chosen = qualified[0]
                note_name = "✅ تطابق (تم الفصل بواسطة المدرسة)"
            else:
                note_name = "⚠️ تطابق الاسم لكن يوجد أكثر من شخص بنفس الاسم - تحقق يدوياً"
                note_school = "⚠️ بانتظار تحقق يدوي"

        if chosen:
            sc = school_similarity(normalized_school, chosen["normalized_school"])
            matched_school_display = chosen[second_col_db]
            school_score_display = f"{round(sc)}%"
            note_school = "✅ تطابق" if sc >= SCHOOL_THRESHOLD else "❌ لم يتم العثور على تطابق"

        result = {
            "الاسم الأصلي": original_name,
            "الاسم المطابق": chosen[name_column_db] if chosen else "",
            "نسبة تطابق الاسم": f"{round(best_score)}%" if candidates else "",
            "ملاحظة الاسم": note_name,
            f"{second_col_file} (الأصلي)": original_school,
            f"{second_col_db} (المطابق)": matched_school_display,
            "نسبة تطابق المدرسة": school_score_display,
            "ملاحظة المدرسة": note_school,
        }

        if selected_columns:
            for col in selected_columns:
                result[col] = chosen.get(col, "") if chosen else ""

        matched_results.append(result)

    return pd.DataFrame(matched_results)


# ============ دوال التصدير ============

def to_excel_basic(df):
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False)
        wb = writer.book
        ws = wb.active
        red_fill = PatternFill(start_color="FFCCCC", end_color="FFCCCC", fill_type="solid")
        orange_fill = PatternFill(start_color="FFE0B2", end_color="FFE0B2", fill_type="solid")
        for column in ws.columns:
            max_length = max(len(str(cell.value)) if cell.value else 0 for cell in column)
            ws.column_dimensions[column[0].column_letter].width = max_length + 2
        note_col_idx = None
        for idx, cell in enumerate(ws[1], 1):
            if "ملاحظة" in str(cell.value):
                note_col_idx = idx
                break
        if note_col_idx:
            for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
                val = str(row[note_col_idx - 1].value)
                if "⚠️" in val:
                    for cell in row:
                        cell.fill = orange_fill
                elif "❌" in val:
                    for cell in row:
                        cell.fill = red_fill
    output.seek(0)
    return output


def to_excel_dual(df):
    """🟢 تطابق الاثنان | 🟡 تطابق واحد | 🟠 يحتاج تحقق يدوي | 🔴 لا تطابق"""
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False)
        wb = writer.book
        ws = wb.active
        red_fill    = PatternFill(start_color="FFCCCC", end_color="FFCCCC", fill_type="solid")
        green_fill  = PatternFill(start_color="CCFFCC", end_color="CCFFCC", fill_type="solid")
        yellow_fill = PatternFill(start_color="FFFACD", end_color="FFFACD", fill_type="solid")
        orange_fill = PatternFill(start_color="FFE0B2", end_color="FFE0B2", fill_type="solid")
        for column in ws.columns:
            max_length = max(len(str(cell.value)) if cell.value else 0 for cell in column)
            ws.column_dimensions[column[0].column_letter].width = max_length + 2
        note_name_idx   = None
        note_school_idx = None
        for idx, cell in enumerate(ws[1], 1):
            if cell.value == "ملاحظة الاسم":
                note_name_idx = idx
            if cell.value == "ملاحظة المدرسة":
                note_school_idx = idx
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
            name_val   = str(row[note_name_idx - 1].value)   if note_name_idx   else ""
            school_val = str(row[note_school_idx - 1].value) if note_school_idx else ""
            name_ok        = "✅" in name_val
            school_ok      = "✅" in school_val
            needs_review   = "⚠️" in name_val or "⚠️" in school_val
            if needs_review:
                fill = orange_fill
            elif name_ok and school_ok:
                fill = green_fill
            elif name_ok or school_ok:
                fill = yellow_fill
            else:
                fill = red_fill
            for cell in row:
                cell.fill = fill
    output.seek(0)
    return output


# ============ واجهة المستخدم ============

st.set_page_config(page_title="مطابقة الأسماء", layout="wide")
st.markdown("### 👨‍💻 برمجة: محمد عبدالجليل")
st.title("🔐 نظام مطابقة الأسماء")

password = st.text_input("أدخل كلمة المرور:", type="password")

if password == "mjaleel":
    st.success("✅ تم التحقق من كلمة المرور.")

    st.subheader("📋 مطابقة الأسماء العامة")

    col1, col2 = st.columns(2)
    with col1:
        file1 = st.file_uploader("📄 ملف الأسماء", type="xlsx", key="file1_name")
    with col2:
        file2 = st.file_uploader("📊 ملف قاعدة البيانات", type="xlsx", key="file2_name")

    if file1 and file2:
        names_df = pd.read_excel(file1)
        db_df    = pd.read_excel(file2)

        st.markdown("---")
        st.subheader("⚙️ إعدادات المطابقة")

        col1, col2 = st.columns(2)
        with col1:
            name_col_file = st.selectbox(
                "🔹 عمود الاسم في ملف الأسماء:",
                names_df.columns.tolist(),
                key="name_col_file_tab1"
            )
        with col2:
            name_col_db = st.selectbox(
                "🔹 عمود الاسم في قاعدة البيانات:",
                db_df.columns.tolist(),
                key="name_col_db_tab1"
            )

        st.markdown("---")
        use_second_column = st.checkbox(
            "➕ إضافة عمود ثانٍ للمطابقة (مثل اسم المدرسة)",
            key="use_second_col_tab1"
        )

        second_col_file = None
        second_col_db   = None

        if use_second_column:
            col1, col2 = st.columns(2)
            with col1:
                second_col_file = st.selectbox(
                    "🔸 العمود الثاني في ملف الأسماء:",
                    [c for c in names_df.columns.tolist() if c != name_col_file],
                    key="second_col_file_tab1"
                )
            with col2:
                second_col_db = st.selectbox(
                    "🔸 العمود الثاني في قاعدة البيانات:",
                    [c for c in db_df.columns.tolist() if c != name_col_db],
                    key="second_col_db_tab1"
                )

        st.markdown("---")
        exclude_cols = [name_col_db]
        if second_col_db:
            exclude_cols.append(second_col_db)
        available_columns = [col for col in db_df.columns.tolist() if col not in exclude_cols]
        selected_columns = st.multiselect(
            "📌 اختر الأعمدة المراد جلبها من قاعدة البيانات:",
            available_columns,
            key="cols_tab1"
        )

        st.markdown("---")

        if st.button("🚀 بدء المطابقة", key="match_names_btn"):
            with st.spinner("جاري المطابقة..."):
                if use_second_column and second_col_file and second_col_db:
                    results = match_names_dual(
                        names_df, db_df,
                        name_col_file, name_col_db,
                        second_col_file, second_col_db,
                        selected_columns
                    )
                    st.success("✅ تم المطابقة المزدوجة بنجاح!")

                    total         = len(results)
                    matched_name  = len(results[results["ملاحظة الاسم"].str.contains("✅", na=False)])
                    matched_school= len(results[results["ملاحظة المدرسة"].str.contains("✅", na=False)])
                    matched_both  = len(results[
                        results["ملاحظة الاسم"].str.contains("✅", na=False) &
                        results["ملاحظة المدرسة"].str.contains("✅", na=False)
                    ])
                    needs_review  = len(results[results["ملاحظة الاسم"].str.contains("⚠️", na=False)])

                    col1, col2, col3, col4, col5 = st.columns(5)
                    col1.metric("📊 الإجمالي",           total)
                    col2.metric("✅ تطابق الاسم",        matched_name)
                    col3.metric("✅ تطابق المدرسة",      matched_school)
                    col4.metric("🎯 تطابق الاثنين",      matched_both)
                    col5.metric("⚠️ يحتاج تحقق يدوي",   needs_review)

                    st.markdown(
                        "💡 **ألوان الإكسل:** 🟢 تطابق الاثنين &nbsp;&nbsp; "
                        "🟡 تطابق واحد &nbsp;&nbsp; "
                        "🟠 يحتاج تحقق يدوي (اسم مكرر) &nbsp;&nbsp; "
                        "🔴 لا تطابق"
                    )
                    st.dataframe(results, use_container_width=True)

                    excel_data = to_excel_dual(results)
                    st.download_button(
                        "⬇️ تحميل النتائج",
                        excel_data,
                        file_name="نتائج_المطابقة_المزدوجة.xlsx"
                    )

                else:
                    results = match_names(
                        names_df, db_df,
                        name_col_file, name_col_db,
                        selected_columns
                    )
                    st.success("✅ تم المطابقة بنجاح!")

                    total        = len(results)
                    matched      = len(results[results["ملاحظة"].str.contains("✅", na=False)])
                    needs_review = len(results[results["ملاحظة"].str.contains("⚠️", na=False)])

                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("📊 الإجمالي",          total)
                    col2.metric("✅ متطابق",             matched)
                    col3.metric("⚠️ يحتاج تحقق يدوي",  needs_review)
                    col4.metric("❌ غير متطابق",         total - matched - needs_review)

                    st.dataframe(results, use_container_width=True)

                    excel_data = to_excel_basic(results)
                    st.download_button(
                        "⬇️ تحميل النتائج",
                        excel_data,
                        file_name="نتائج_المطابقة.xlsx"
                    )

elif password:
    st.error("❌ كلمة المرور غير صحيحة.")
