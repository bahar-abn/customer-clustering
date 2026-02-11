"""
ماژول خوشه‌بندی
شامل الگوریتم‌های K-Means و Hierarchical Clustering
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

def find_optimal_kmeans_k(data, max_k=10):
    """
    پیدا کردن تعداد بهینه خوشه برای K-Means با استفاده از:
    1. روش Elbow
    2. امتیاز Silhouette
    
    پارامترها:
    data: داده‌های مقیاس‌سازی شده
    max_k: حداکثر تعداد خوشه
    
    خروجی:
    inertia_values: لیست مقادیر اینرسی
    silhouette_scores: لیست امتیازات silhouette
    optimal_k: تعداد بهینه خوشه
    """
    inertia_values = []
    silhouette_scores = []
    
    for k in range(2, max_k + 1):
        # ایجاد مدل K-Means
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(data)
        
        # محاسبه اینرسی (مجموع مربعات فاصله نقاط از مرکز خوشه)
        inertia_values.append(kmeans.inertia_)
        
        # محاسبه امتیاز Silhouette
        silhouette_sil = silhouette_score(data, labels)
        silhouette_scores.append(silhouette_sil)
        
        print(f"📊 k={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={silhouette_sil:.4f}")
    
    # پیدا کردن بهترین k بر اساس silhouette
    optimal_k = np.argmax(silhouette_scores) + 2
    
    return inertia_values, silhouette_scores, optimal_k

def perform_kmeans(data, n_clusters):
    """
    اجرای الگوریتم K-Means
    
    پارامترها:
    data: داده‌های مقیاس‌سازی شده
    n_clusters: تعداد خوشه
    
    خروجی:
    model: مدل آموزش دیده
    labels: برچسب خوشه‌ها
    """
    # ایجاد و آموزش مدل
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(data)
    
    # محاسبه متریک‌های ارزیابی
    sil_score = silhouette_score(data, labels)
    db_score = davies_bouldin_score(data, labels)
    
    print(f"🎯 K-Means با {n_clusters} خوشه:")
    print(f"   امتیاز Silhouette: {sil_score:.4f}")
    print(f"   امتیاز Davies-Bouldin: {db_score:.4f}")
    
    return model, labels

def perform_hierarchical_clustering(data, n_clusters, linkage_method='ward'):
    """
    اجرای الگوریتم خوشه‌بندی سلسله‌مراتبی
    
    پارامترها:
    data: داده‌های مقیاس‌سازی شده
    n_clusters: تعداد خوشه
    linkage_method: روش اتصال ('ward', 'complete', 'average', 'single')
    
    خروجی:
    model: مدل آموزش دیده
    labels: برچسب خوشه‌ها
    """
    # ایجاد و آموزش مدل
    model = AgglomerativeClustering(
        n_clusters=n_clusters, 
        linkage=linkage_method
    )
    labels = model.fit_predict(data)
    
    # محاسبه متریک‌های ارزیابی
    sil_score = silhouette_score(data, labels)
    db_score = davies_bouldin_score(data, labels)
    
    print(f"🎯 Hierarchical Clustering با {n_clusters} خوشه (روش {linkage_method}):")
    print(f"   امتیاز Silhouette: {sil_score:.4f}")
    print(f"   امتیاز Davies-Bouldin: {db_score:.4f}")
    
    return model, labels

def calculate_linkage_matrix(data, method='ward'):
    """
    محاسبه ماتریس اتصال برای دندروگرام
    
    پارامترها:
    data: داده‌های مقیاس‌سازی شده
    method: روش اتصال
    
    خروجی:
    linkage_matrix: ماتریس اتصال
    """
    linkage_matrix = linkage(data, method=method)
    return linkage_matrix

def get_cluster_statistics(df, labels, feature_columns):
    """
    محاسبه آمار توصیفی هر خوشه
    
    پارامترها:
    df: دیتافریم اصلی
    labels: برچسب خوشه‌ها
    feature_columns: ستون‌های ویژگی
    
    خروجی:
    cluster_stats: دیتافریم آمار هر خوشه
    """
    # اضافه کردن برچسب خوشه به دیتافریم
    df_with_clusters = df.copy()
    df_with_clusters['Cluster'] = labels
    
    # محاسبه آمار برای هر خوشه
    cluster_stats = df_with_clusters.groupby('Cluster')[feature_columns].agg([
        'count', 'mean', 'std', 'min', 'max'
    ]).round(2)
    
    # محاسبه اندازه هر خوشه
    cluster_sizes = df_with_clusters['Cluster'].value_counts().sort_index()
    print(f"📊 اندازه خوشه‌ها:\n{cluster_sizes}")
    
    return cluster_stats, cluster_sizes

# مثال استفاده (برای تست)
if __name__ == "__main__":
    print("🧪 تست ماژول خوشه‌بندی")