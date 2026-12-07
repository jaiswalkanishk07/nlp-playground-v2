import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
from algorithms import mining, preprocessing, representation, language, classification

class Experiments(unittest.TestCase):
    def test_mining(self):
        r=mining({'text':'<p>Apple apple pear</p>','html':True})
        self.assertEqual(r['metrics']['Tokens'],3)
        self.assertEqual(r['tables'][0]['rows'][0][:2],['apple',2])
    def test_stemming(self):
        r=preprocessing({'text':'Running studies!','morph':'stem','stop':False})
        self.assertEqual(r['stages'][-1]['tokens'],['run','studi'])
    def test_representation(self):
        r=representation({'text':'apple pear\napple banana','mode':'tfidf'})
        self.assertEqual(r['tables'][0]['rows'][0],['apple',1,2,2,0.0])
        self.assertEqual(r['tables'][1]['rows'][0][1],0)
        self.assertEqual(r['tables'][2]['rows'][0][2],0)
        r=representation({'text':'apple pear\napple banana','mode':'integer','length':3})
        self.assertEqual(r['tables'][1]['rows'][0][-1],'[1, 3, 0]')
    def test_language(self):
        r=language({'text':'i like tea\ni like tea\ni like coffee','n':2,'prompt':'like'})
        self.assertEqual(r['tables'][1]['rows'][0],['tea',2,0.666667])
        self.assertEqual(language({'text':'i like tea','n':2,'prompt':'unknown'})['chart']['items'],[])
    def test_classification(self):
        r=classification({'text':'yes | good nice\nno | bad awful','query':'good','test':'yes | nice\nno | bad'})
        self.assertEqual(r['metrics']['Prediction'],'yes')
        self.assertEqual(r['metrics']['Test accuracy'],'100.0% (2 samples)')
        self.assertAlmostEqual(sum(v for _,v in r['chart']['items']),1)

if __name__=='__main__': unittest.main()
