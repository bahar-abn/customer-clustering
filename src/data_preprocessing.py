"""
ماژول پیش‌پردازش داده‌ها
شامل توابع برای بارگذاری، پاکسازی و مقیاس‌سازی داده‌ها
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os

def load_data(file_path):
    """
    تابع بارگذاری داده‌ها از فایل CSV
    
    پارامترها:
    file_path: مسیر فایل CSV
    
    خروجی:
    دیتافریم پانداس
    """
    try:
        # بارگذاری فایل CSV
        df = pd.read_csv(file_path)
        print(f"✅ داده‌ها با موفقیت بارگذاری شدند. تعداد رکوردها: {len(df)}")
        print(f"📊 ستون‌های موجود: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"❌ خطا در بارگذاری داده‌ها: {e}")
        return None

def clean_data(df):
    """
    تابع پاکسازی داده‌ها
    
    پارامترها:
    df: دیتافریم ورودی
    
    خروجی:
    دیتافریم پاکسازی شده
    """
    # ایجاد کپی از دیتافریم
    df_clean = df.copy()
    
    # بررسی مقادیر گمشده
    missing_values = df_clean.isnull().sum()
    print(f"🔍 مقادیر گمشده در هر ستون:\n{missing_values}")
    
    # حذف ردیف‌های دارای مقادیر گمشده
    df_clean = df_clean.dropna()
    
    # حذف ردیف‌های تکراری
    initial_count = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    final_count = len(df_clean)
    
    if initial_count > final_count:
        print(f"🗑️ {initial_count - final_count} ردیف تکراری حذف شد")
    
    # بررسی outliers با روش IQR
    numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = df_clean[(df_clean[col] < Q1 - 1.5 * IQR) | (df_clean[col] > Q3 + 1.5 * IQR)]
        print(f"📈 ستون {col}: {len(outliers)} مقدار پرت")
    
    return df_clean

def encode_categorical(df):
    """
    تابع تبدیل متغیرهای категоری به عددی
    
    پارامترها:
    df: دیتافریم ورودی
    
    خروجی:
    دیتافریم با متغیرهای عددی
    """
    df_encoded = df.copy()
    
    # تبدیل ستون Gender به عدد (Male=0, Female=1)
    if 'Gender' in df_encoded.columns:
        df_encoded['Gender'] = df_encoded['Gender'].map({'Male': 0, 'Female': 1})
        print("🔄 ستون Gender به عدد تبدیل شد")
    
    return df_encoded

def scale_features(df, feature_columns, method='standard'):
    """
    تابع مقیاس‌سازی ویژگی‌ها
    
    پارامترها:
    df: دیتافریم ورودی
    feature_columns: لیست ستون‌های مورد نظر برای مقیاس‌سازی
    method: روش مقیاس‌سازی ('standard' یا 'minmax')
    
    خروجی:
    دیتافریم با ویژگی‌های مقیاس‌سازی شده
    """
    df_scaled = df.copy()
    
    # انتخاب روش مقیاس‌سازی
    if method == 'standard':
        scaler = StandardScaler()
        method_name = "StandardScaler (میانگین 0، انحراف معیار 1)"
    elif method == 'minmax':
        scaler = MinMaxScaler()
        method_name = "MinMaxScaler (بازه 0 تا 1)"
    else:
        raise ValueError("❌ روش مقیاس‌سازی نامعتبر است")
    
    # اعمال مقیاس‌سازی
    df_scaled[feature_columns] = scaler.fit_transform(df[feature_columns])
    print(f"📐 مقیاس‌سازی با {method_name} انجام شد")
    
    return df_scaled, scaler

def save_processed_data(df, file_path):
    """
    تابع ذخیره داده‌های پردازش شده
    
    پارامترها:
    df: دیتافریم
    file_path: مسیر ذخیره
    """
    try:
        df.to_csv(file_path, index=False)
        print(f"💾 داده‌های پردازش شده در {file_path} ذخیره شد")
    except Exception as e:
        print(f"❌ خطا در ذخیره داده‌ها: {e}")

# مثال استفاده (برای تست)
if __name__ == "__main__":
    print("🧪 تست ماژول پیش‌پردازش داده‌ها")