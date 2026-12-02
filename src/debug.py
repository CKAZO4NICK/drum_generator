import pickle
import glob

batch_files = glob.glob('checkpoints/temp_batch_*.pkl')

if batch_files:
    with open(batch_files[0], 'rb') as f:
        data = pickle.load(f)
        guitar, drums = data[0]
        
        print("Довжина списку гітари:", len(guitar))
        print("Перший елемент списку гітари:", guitar[0])
        print("Тип першого елемента:", type(guitar[0]))