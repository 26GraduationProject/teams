import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def run_visualization(features, labels, output_filename="cluster_plot.png"):
    print("[Step 3] 2차원 시각화를 위한 t-SNE 차원 축소를 시작합니다... (시간이 조금 걸릴 수 있습니다)")
    
    # [핵심] 시각화할 때도 코사인 거리를 사용하도록 metric='cosine' 추가
    tsne = TSNE(n_components=2, metric='cosine', random_state=42)
    reduced_features = tsne.fit_transform(features)
    
    print(f"[Step 3] 차원 축소 완료. '{output_filename}' 파일로 산점도를 저장합니다.")
    
    # 시각화 설정
    plt.figure(figsize=(12, 8))
    
    noise_mask = (labels == -1)
    core_mask = (labels != -1)
    
    plt.scatter(reduced_features[noise_mask, 0], reduced_features[noise_mask, 1], 
                c='lightgray', s=10, alpha=0.5, label='Noise (-1)')
    
    scatter = plt.scatter(reduced_features[core_mask, 0], reduced_features[core_mask, 1], 
                          c=labels[core_mask], cmap='Spectral', s=15, alpha=0.8)
    
    plt.colorbar(scatter, label='Cluster Label')
    plt.title('HDBSCAN Clustering Result (t-SNE 2D Projection)')
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.legend()
    
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print("[Step 3] 시각화 이미지 저장 완료!")