import sys

from ai_reacting_flows.databases_processing.database_processing import LearningDatabase

# Inputs: dtb_processing.yaml, or the file given as argument (dtb_processing_aug.yaml: augmented database)
# python dtb_processing.py [inputs file]
params_file = sys.argv[1] if len(sys.argv) > 1 else "dtb_processing.yaml"

# Function applied on the HRR normalized in [0, 1] (undersample_HRR, undersample_HRR_bins)
def fHRR(x):
    return 1.0+5.0*x

# Function applied on Omega [-], in units of sigma_k (undersample_Omega_bins)
def fOmega(x):
    return 1.0+x

database = LearningDatabase(params_file)
database.apply_temperature_threshold()

# Inactive states (chemistry negligible over dt [s], time step of the database)
#database.skip_inactive_points(dt=1.0e-6, scatter_vars=["Temperature", "H2O"])   # scatter_vars: plot of the kept and removed points
#database.compare_resampled_pdfs("Temperature")   # T distribution before and after the removal

# Undersampling (at most one): n_samples below the size of the database
# database.undersample_HRR("Temperature", "H2O", hrr_func = fHRR, keep_low_c = True, n_samples = 1000000, n_bins = 100, plot_distrib = True)
# database.undersample_HRR_bins("Temperature", "H2O", hrr_func = fHRR, keep_low_c = True, n_samples = 1000000, n_bins = 100)
# database.undersample_Omega_bins("Temperature", "H2O", omega_func = fOmega, n_samples = 1000000, n_bins = 100)

database.pdf_Omega()                 # PDFs of Omega and log10(Omega), the norm of the scaled increments of the loss weights
database.clusterize_dataset() # Log_transform (if required) > Scale (StandardScaler, same for all dtb) > Clusterize
database.visualize_clusters("Temperature", "H2O")   # Clusters in the (T, H2O) plane, to check the split
database.process_database(plot_distributions=True, distribution_species=["Temperature","C2H5OH","H2O","CO","OH"])
