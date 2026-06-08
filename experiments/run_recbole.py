from recbole.quick_start import run_recbole

# model = 'Random'
# model = 'Pop'
# model = 'BPR'
# model = 'LightGCN'
# model = 'EASE'
model = 'MultiVAE'

print("Running " + model + " model")
run_recbole(
    model= model,
    # dataset='ml100k_imdb',
    # config_file_list=['../dataset/output/recbole/ml100k_imdb.yaml'],
    dataset='book-crossing',
    config_file_list=['../dataset/output/recbole/book_crossing.yaml'],
    
    config_dict={
        'topk': [10],
        'tail_ratio': 0.8,
        'valid_metric': 'Recall@10',
        'metrics': ['Recall', 'Precision', 'NDCG', #user
                    #'GenderNDCG', 'GenderRecall', #ml100k
                    'AgeNDCG', 'AgeRecall', #bx
                    'ProviderItemCoverage', 'ProviderMeanExposure', #provider (production company)
                    'UpstreamItemCoverage', 'UpstreamMeanExposure', #upstream (actors, directors, writers)
                    'SystemItemCoverage', 'SystemMeanExposure', 'SystemGiniIndex', #system (movie platform)
                    'ItemCoverage','GiniIndex', 'ShannonEntropy', 'TailPercentage'], #overall (recommender system)
        #'metrics':['Recall', 'Precision', 'NDCG', 'GiniIndex', 'ShannonEntropy', 'TailPercentage', 'ItemCoverage'] #user
    }
)


