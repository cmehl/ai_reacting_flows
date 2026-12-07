from ai_reacting_flows.databases_processing.database_processing import LearningDatabase

# Function applied on the HRR normalized in [0, 1] (undersample_HRR, undersample_HRR_bins)
def fHRR(x):
    return 1.0+5.0*x

# Function applied on Omega [-], in units of sigma_k (undersample_Omega_bins)
def fOmega(x):
    return 1.0+x

database = LearningDatabase()
database.apply_temperature_threshold()

# Inactive states (chemistry negligible over dt [s], time step of the database)
#database.skip_inactive_points(dt=5.0e-7, scatter_vars=["Temperature", "H2O"])   # scatter_vars: plot of the kept and removed points
#database.compare_resampled_pdfs("Temperature")   # T distribution before and after the removal

# Undersampling (at most one): n_samples below the size of the database
# database.undersample_HRR("Temperature", "H2O", hrr_func = fHRR, keep_low_c = True, n_samples = 1000000, n_bins = 100, plot_distrib = True)
# database.undersample_HRR_bins("Temperature", "H2O", hrr_func = fHRR, keep_low_c = True, n_samples = 1000000, n_bins = 100)
# database.undersample_Omega_bins("Temperature", "H2O", omega_func = fOmega, n_samples = 1000000, n_bins = 100)
# database.undersample_1D("Temperature", min_count = 1, plot_distrib = True)
# database.undersample_2D("PC1", "PC2", min_count = 300, plot_distrib = True)
# database.undersample_Omega(Omega_min = 1.0e-4, min_count = 2000, plot_distrib = True)

database.clusterize_dataset() # Log_transform (if required) > Scale (StandardScaler, same for all dtb) > Clusterize
database.visualize_clusters("Temperature", "H2O")   # Clusters in the (T, H2O) plane, to check the split
database.process_database(plot_distributions=True, distribution_species=["Temperature","H2","H2O","OH"])
