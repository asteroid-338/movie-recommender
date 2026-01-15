from flask import Flask, request, jsonify, render_template
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# データの読み込み
movies = pd.read_csv('movies_100k.csv')
ratings = pd.read_csv('ratings_100k.csv')

# 映画×ユーザーの行列作成（コサイン類似度用）
movie_matrix = ratings.pivot(index='movieId', columns='userId', values='rating').fillna(0)
# 映画間の類似度行列を計算
item_sim = cosine_similarity(movie_matrix)
item_sim_df = pd.DataFrame(item_sim, index=movie_matrix.index, columns=movie_matrix.index)

@app.route('/')
def index():
    # 選択肢として映画リストを渡す
    movie_list = movies.head(100).to_dict(orient='records') # 動作軽量化のため100件
    return render_template('index.html', movies=movie_list)

@app.route('/recommend', methods=['POST'])
def recommend():
    selected_ids = request.json.get('movie_ids', [])
    
    if not selected_ids:
        # 未選択時：平均評価が高い順（評価数30以上のものから抽出）
        avg_ratings = ratings.groupby('movieId')['rating'].agg(['mean', 'count'])
        top_ids = avg_ratings[avg_ratings['count'] > 30].sort_values(by='mean', ascending=False).head(5).index
    else:
        # 選択時：選択された各映画に似ているスコアを合算
        selected_ids = [int(i) for i in selected_ids]
        # 類似度行列から選択された映画の列を抽出し、合計スコアを算出
        sim_scores = item_sim_df[selected_ids].sum(axis=1)
        # 既に選択した映画を除外して上位5件
        top_ids = sim_scores.drop(selected_ids, errors='ignore').sort_values(ascending=False).head(5).index

    results = movies[movies['movieId'].isin(top_ids)].to_dict(orient='records')
    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True)