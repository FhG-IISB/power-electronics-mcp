"""lepy.thermal — fast thermal network building blocks for power-electronics cells (cell-thermal, 2026-11).
spreading: multilayer rectangular flux channel (Muzychka series, N orthotropic layers, contacts, R-matrix of several sources)
convection: air properties, h(T) natural/forced for plate-fin heat sinks and plates, fin efficiency, radiation
layers: via-field k, PCB sub-layers, solder with voids, TIM bond line + contact
uncertainty: Latin hypercube propagation, percentile bands, tornado
elmerheat: Elmer steady heat SIF on stackmesh meshes (reference model), run via lepy.elmer.solve"""
