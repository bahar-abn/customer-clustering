#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
پروژه سیستم خوشه‌بندی مشتریان
Customer Clustering System
نویسنده: [نام شما]
تاریخ: [تاریخ]
"""

import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ایمپورت ماژول‌های پروژه
from src.data_preprocessing import (
    load_data, clean_data, encode_categorical,
    scale_features, save_processed_data
)
from src.clustering import (
    find_optimal_kmeans_k, perform_kmeans,
    perform_hierarchical_clustering, calculate_linkage_matrix,
    get_cluster_statistics
)
from src.visualization import (
    plot_elbow_method, plot_silhouette_scores,
    plot_dendrogram, plot_clusters_2d,
    plot_cluster_profiles, plot_pairplot
)
from src.business_analysis import (
    analyze_cluster_business_value,
    generate_customer_segments_description,
    generate_marketing_strategies,
    save_business_report
)

def main():
    """
    تابع اصلی برنامه
    """
    print("=" * 60)
    print("🏢 سیستم خوشه‌بندی مشتریان")
    print("=" * 60)
    
    # ================ مرحله ۱: بارگذاری داده‌ها ================
    print("\n📂 مرحله ۱: بارگذاری داده‌ها")
    print("-" * 40)
    
    data_path = "data/raw/customer_data.csv"
    df = load_data(data_path)
    
    if df is None:
        print("❌ برنامه متوقف شد - خطا در بارگذاری داده‌ها")
        return
    
    print(f"📊 شکل دیتافریم: {df.shape}")
    print(df.head())
    
    # ================ مرحله ۲: پیش‌پردازش داده‌ها ================
    print("\n🧹 مرحله ۲: پیش‌پردازش داده‌ها")
    print("-" * 40)
    
    # پاکسازی داده‌ها
    df_clean = clean_data(df)
    
    # کدگذاری متغیرهای category
    df_encoded = encode_categorical(df_clean)
    
    # انتخاب ویژگی‌ها برای خوشه‌بندی
    feature_columns = ['Annual Income (k$)', 'Spending Score (1-100)', 'Age']
    feature_names = ['درآمد سالانه (هزار دلار)', 'امتیاز خرج کردن', 'سن']
    
    # اضافه کردن جنسیت اگر موجود باشد
    if 'Gender' in df_encoded.columns:
        feature_columns.append('Gender')
        feature_names.append('جنسیت (۰=مرد، ۱=زن)')
    
    # مقیاس‌سازی ویژگی‌ها
    df_scaled, scaler = scale_features(df_encoded, feature_columns, method='standard')
    
    # ذخیره داده‌های پردازش شده
    processed_path = "data/processed/scaled_customer_data.csv"
    save_processed_data(df_scaled, processed_path)
    
    # داده برای خوشه‌بندی
    X = df_scaled[feature_columns].values
    
    # ================ مرحله ۳: تعیین تعداد بهینه خوشه ================
    print("\n📊 مرحله ۳: تعیین تعداد بهینه خوشه")
    print("-" * 40)
    
    max_k = 10
    inertia_values, silhouette_scores, optimal_k = find_optimal_kmeans_k(X, max_k)
    print(f"✅ تعداد بهینه خوشه بر اساس Silhouette: {optimal_k}")
    
    # رسم نمودارهای تعیین تعداد خوشه
    plot_elbow_method(inertia_values, max_k, "outputs/figures/elbow_method.png")
    plot_silhouette_scores(silhouette_scores, max_k, optimal_k, 
                          "outputs/figures/silhouette_analysis.png")
    
    # ================ مرحله ۴: اجرای خوشه‌بندی ================
    print("\n🤖 مرحله ۴: اجرای الگوریتم‌های خوشه‌بندی")
    print("-" * 40)
    
    # روش ۱: K-Means
    print("\n📌 الگوریتم K-Means:")
    kmeans_model, kmeans_labels = perform_kmeans(X, optimal_k)
    
    # روش ۲: Hierarchical Clustering
    print("\n📌 الگوریتم خوشه‌بندی سلسله‌مراتبی:")
    hierarchical_model, hierarchical_labels = perform_hierarchical_clustering(
        X, optimal_k, linkage_method='ward'
    )
    
    # انتخاب بهترین نتایج (بر اساس silhouette)
    kmeans_sil = silhouette_score(X, kmeans_labels)
    hier_sil = silhouette_score(X, hierarchical_labels)
    
    if kmeans_sil >= hier_sil:
        best_labels = kmeans_labels
        best_method = "K-Means"
    else:
        best_labels = hierarchical_labels
        best_method = "Hierarchical Clustering"
    
    print(f"\n🏆 روش برتر: {best_method} (Silhouette: {max(kmeans_sil, hier_sil):.4f})")
    
    # ================ مرحله ۵: مصورسازی نتایج ================
    print("\n🎨 مرحله ۵: مصورسازی نتایج")
    print("-" * 40)
    
    # رسم دندروگرام
    linkage_matrix = calculate_linkage_matrix(X, method='ward')
    plot_dendrogram(linkage_matrix, "outputs/figures/dendrogram.png")
    
    # رسم خوشه‌ها در فضای دوبعدی
    plot_clusters_2d(X, best_labels, 0, 1, 
                    feature_names[0], feature_names[1],
                    "outputs/figures/clusters_income_vs_spending.png")
    
    plot_clusters_2d(X, best_labels, 0, 2,
                    feature_names[0], feature_names[2],
                    "outputs/figures/clusters_income_vs_age.png")
    
    # آمار خوشه‌ها
    df_with_clusters = df_encoded.copy()
    df_with_clusters['Cluster'] = best_labels
    
    cluster_stats, cluster_sizes = get_cluster_statistics(
        df_with_clusters, best_labels, feature_columns
    )
    
    # رسم پروفایل خوشه‌ها
    plot_cluster_profiles(cluster_stats, feature_names,
                         "outputs/figures/cluster_profiles.png")
    
    # رسم Pairplot
    plot_pairplot(X, best_labels, feature_columns, feature_names,
                 "outputs/figures/pairplot.png")
    
    # ================ مرحله ۶: تحلیل بیزنسی ================
    print("\n💼 مرحله ۶: تحلیل بیزنسی و استراتژی‌های بازاریابی")
    print("-" * 40)
    
    # تحلیل ارزش تجاری
    business_analysis = analyze_cluster_business_value(df_with_clusters, feature_columns)
    print("\n📊 تحلیل ارزش تجاری خوشه‌ها:")
    print(business_analysis.to_string(index=False))
    
    # تولید توضیحات بخش‌ها
    segment_descriptions = generate_customer_segments_description(business_analysis)
    
    print("\n📋 توضیحات بخش‌های مشتریان:")
    for cluster_id, desc in segment_descriptions.items():
        print(f"\nخوشه {cluster_id}: {desc['name']}")
        print(f"   {desc['description']}")
    
    # تولید استراتژی‌های بازاریابی
    strategies = generate_marketing_strategies(segment_descriptions)
    
    print("\n🎯 استراتژی‌های بازاریابی پیشنهادی:")
    for cluster_id, strategy in strategies.items():
        print(f"\nخوشه {cluster_id}: {strategy['segment_name']}")
        print(f"   {strategy['full_strategy']}")
    
    # ذخیره گزارش بیزنسی
    report_path = "outputs/reports/cluster_analysis_report.xlsx"
    save_business_report(business_analysis, segment_descriptions, strategies, report_path)
    
    # ================ مرحله ۷: خلاصه نهایی ================
    print("\n✨ مرحله ۷: خلاصه پروژه")
    print("-" * 40)
    
    print(f"""
    📊 خلاصه نهایی پروژه خوشه‌بندی مشتریان:
    
    1️⃣ داده‌ها: {len(df)} مشتری با {len(df.columns)} ویژگی
    2️⃣ پیش‌پردازش: حذف outliers، مقیاس‌سازی StandardScaler
    3️⃣ تعداد بهینه خوشه: {optimal_k} (بر اساس Silhouette Score)
    4️⃣ روش برتر: {best_method} با امتیاز {max(kmeans_sil, hier_sil):.4f}
    5️⃣ توزیع مشتریان: {dict(cluster_sizes)}
    6️⃣ گزارشات: 
       - نمودارها در پوشه outputs/figures/
       - گزارش بیزنسی در {report_path}
    
    ✅ پروژه با موفقیت کامل شد!
    """)

if __name__ == "__main__":
    main()