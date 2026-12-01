"""
dual.py
-----------

Analysis and graphing of values extracted from analysis of the Dual specifically related to
each club and the club limit constraints.

"""

# Import libraries
import pandas as pd
import numpy as np
from scipy.spatial import distance
from scipy.spatial.distance import cdist
from sklearn import cluster
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import SpectralClustering
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from pathlib import Path
from pandas.plotting import parallel_coordinates
import warnings

warnings.filterwarnings('ignore')

#np.set_printoptions(threshold=np.inf)
np.set_printoptions(linewidth=120)

#import data
df_avg = pd.read_csv(Path('results/club_summary_milp_H3.csv'))
df_totals = pd.read_csv(Path('results/club_strength_milp_H3.csv'))
df_avg_norm = df_avg.copy()

print(df_avg)
print(df_totals)
print("hello world!")

xNames = ['avg_squad_players', 'avg_starting_players','limit_frequency','avg_expected_squad_points','avg_expected_xi_points','season_real_squad_points','season_real_xi_points','avg_gw_t_dual']
xNames2 = ['avg_squad_players',	'avg_starting_players',	'limit_frequency',	'avg_expected_squad_points', 'avg_expected_xi_points',	'season_real_squad_points',	'season_real_xi_points', 'avg_gw_t_dual']

output_dir = Path('results/figures')
output_dir.mkdir(parents=True, exist_ok=True)

normal_columns = df_avg.columns.difference(['club'])
df_avg_norm[normal_columns] = (df_avg[normal_columns] - df_avg[normal_columns].mean()) /df_avg[normal_columns].std()

def plot_pair(df, Xnames, GroupLabel):
    if GroupLabel=='none':
        sns.pairplot(df[Xnames], palette='bright')
    else:
        p = sns.pairplot(df[Xnames + [GroupLabel]], hue = GroupLabel, palette='bright')
    plt.show()
    plt.clf()
    
def plot_parallel(df, Xnames, ClusterLabel):
    ColMeans_df = df[Xnames + [ClusterLabel]].groupby([ClusterLabel]).mean().reset_index(names=ClusterLabel)  # Reset_Index pulls the ClusterLabel into the rows
    plt.figure(figsize=(10,2))
    # As of pandas 3.1., color length vs # of X's must match by default, so don't specify explicit colors.  pd.plotting.parallel_coordinates(ColMeans_df, ClusterLabel, Xnames, color=('r', 'g', 'b', 'y'))
    pd.plotting.parallel_coordinates(ColMeans_df, ClusterLabel, Xnames)  #, color=('r', 'g', 'b', 'y'))
    plt.title("Parallel Coordinates Plot for Mean Attribute Values, by " + ClusterLabel)
    plt.show()
    plt.clf()

#plot_pair(df1, xNames, 'club')    

density1 = sns.displot(data = df_totals, x = 'starting_players', hue = 'club',  multiple = 'stack', kind = 'kde')
plt.title("Density Plot of Starting Player Contribution by Club")
path1 = output_dir / "density1.png"
plt.savefig(path1,dpi=300,bbox_inches='tight')
plt.show()
plt.close()

density2 = sns.displot(data = df_totals, x = 'expected_squad_points', hue = 'club',  multiple = 'stack', kind = 'kde')
plt.title("Density Plot of Expected Squad Points by Club")
path2 = output_dir / "density2.png"
plt.savefig(path2,dpi=300,bbox_inches='tight')
plt.show()
plt.close()

plt.figure(figsize=(8,5))
bar1 = sns.barplot(data = df_avg, x = 'club', y = 'avg_gw_t_dual',hue ='club',palette= 'viridis')
plt.title("Average Shadow Value of 3 Player Limit Constraint")
plt.xticks(rotation=45, ha="right")
path3 = output_dir / "bar1.png"
plt.savefig(path3,dpi=300,bbox_inches='tight')
plt.show()
plt.close()

plt.figure(figsize=(8,5))
bar2 = sns.barplot(data = df_avg, x = 'club', y = 'season_real_squad_points',hue ='club',palette= 'turbo')
plt.title("Real Squad Point Contribution")
plt.xticks(rotation=45, ha="right")
path4 = output_dir / "bar2.png"
plt.savefig(path4,dpi=300,bbox_inches='tight')
plt.show()
plt.close()


plt.figure(figsize=(14, 8))
parallel_coordinates(
    df_avg_norm,
    class_column="club",
    cols=xNames2,
    alpha=0.7,
    linewidth=1.5
)

plt.title("Parallel Coordinates: Club Average Metrics")
#plt.ylabel("Normalized Average (0–1)")
plt.xticks(rotation=30, ha="right")
plt.legend(
    title="Club",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)
plt.yticks([])
plt.tight_layout()
path5 = output_dir / "parallel_club_avg.png"
plt.savefig(path5,dpi=300,bbox_inches='tight')
##
plt.show()
plt.close()
print('test1')
#Normalize data