
modelName = 'GRU_norm_layer4'

args = {}
args['outputDir'] = '/scratch/aplet/output_' + modelName
args['datasetPath'] = '/scratch/aplet/parsed_data'
args['seqLen'] = 150
args['maxTimeSeriesLen'] = 1200
args['batchSize'] = 32
args['lrStart'] = 0.03 # 0.02
args['lrEnd'] = 0.02
args['nUnits'] = 1024 
args['nBatch'] = 20000 #30000
args['nLayers'] = 3 # 2
args['seed'] = 0
args['nClasses'] = 40
args['nInputFeatures'] = 256
args['nHeads'] = 8
args['dropout'] = 0.4 # 0.4
args['whiteNoiseSD'] = 0.5 # 0.8
args['constantOffsetSD'] = 0.2 # 0.2
args['gaussianSmoothWidth'] = 1.5 # 1.0
args['strideLen'] = 4
args['kernelLen'] = 16 # 16
args['bidirectional'] = True
args['l2_decay'] = 1e-5

from neural_decoder.neural_decoder_trainer import trainModel

trainModel(args)
