import sys; sys.path.insert(0,'.'); from prompts import parse_answer as f
L=list('ABCDEF'); T={'A':'A','B.':'B','Answer: C':'C','(D)':'D','The answer is E.':'E','**B. केवल व':'B','উত্তর: A. রস ও ব':'A','উত্তৰ: F':'F',
 'A plant used for fever':None,'Image 1: this shows a plant. The answer is C':'C','ছবি ১: এই ছবিতে':None,'A. Image 2':'A','Not sure':None,'I am not sure':None,'':None,
 'E. এগুলির':'E','A. हाँ':'A','It is B':'B','Option D':'D','A is correct':'A'}
bad={k:(f(k,L),v) for k,v in T.items() if f(k,L)!=v}; print('parser tests', len(T), 'failed', bad or 'none')
