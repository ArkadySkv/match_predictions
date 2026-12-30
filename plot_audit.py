import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 1. Temporal Stability
stab = pd.read_csv('audit_temporal_stability.csv')
ax1.plot(stab['month'], stab['mae_avg'], marker='o', linewidth=2, markersize=8, color='#2ca02c')
ax1.set_title('Temporal Stability (MAE by Month)\nCV = 0.012 (Highly Stable)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Average MAE')
ax1.tick_params(axis='x', rotation=45)

# 2. Top Feature Importance (для home_goals_90)
imp = pd.read_csv('audit_feature_importance.csv')
top_home = imp[imp['target'] == 'home_goals_90'].nlargest(8, 'importance')
sns.barplot(x='importance', y='feature', data=top_home, ax=ax2, palette='Blues_r')
ax2.set_title('Top 8 Features (Permutation Importance)\nfor home_goals_90', fontsize=12, fontweight='bold')
ax2.set_xlabel('Importance')
ax2.set_ylabel('')

plt.tight_layout()
plt.savefig('audit_summary_plots.png', dpi=300, bbox_inches='tight')
plt.show()
