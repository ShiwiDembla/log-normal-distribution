import warnings

import numpy as np
import pandas as pd
from scipy.stats import lognorm, kstest


class MFOCostSampler:
    def __init__(self, input_df):
        """
        Initialize the MFO Cost Sampler
        Args:
            input_file (str): Path to excel file containing project data
        """
        self.cost_per_mfo = None
        self.bus_names = None
        self.selected_projects_from_sample = []
        self.exclude_projects = []
        self.mu = None
        self.sigma = None
        self.sample_size = 100
        self.df = input_df

    def load_and_process_data(self):
        """
        Step 1-3: Load CSV, replace data points to 0, handle null values
        """
        try:
            # Extracing 'Bus Name' and 'Cost Per MFO($/kW)'
            self.bus_names = self.df['Bus Name'].values
            # Convert to numeric, non-numeric values become NaN
            data = pd.to_numeric(self.df['Cost Per MFO($/kW)'], errors='coerce')

            # Step2: Replace NaN and negative values with 0
            data = data.fillna(0)
            data = data.clip(lower=0)
            self.cost_per_mfo = data

            # For distribution fitting, replace 0 with a small value
            self.cost_per_mfo[self.cost_per_mfo == 0.0] = 0.1

            print(f"Loaded {len(self.cost_per_mfo)} valid projects")
            return self.cost_per_mfo
        except FileNotFoundError:
            print(f"Error: File {self.input_file} not found")
            return None
        except pd.errors.EmptyDataError:
            print("Error: CSV file is empty")
            return None
        except Exception as e:
            print(f"Error processing data: {e}")
            return None

    def fit_lognormal_distribution(self):
        """
        Step 4: Fit log-normal distribution to the data

        Returns:
            tuple[float, float]: The fitted parameters (mu, sigma)
        """
        if np.any(self.cost_per_mfo <= 0):
            raise ValueError("Log-normal fitting requires all values to be positive")

        # Fit log-normal distribution
        shape, loc, scale = lognorm.fit(self.cost_per_mfo, floc=0) 

        self.sigma = shape
        self.mu = np.log(scale)

        # Debug information
        n_samples = len(self.cost_per_mfo)
        print(f"Number of samples: {n_samples}")
        print(f"Data range: [{np.min(self.cost_per_mfo):.2f}, {np.max(self.cost_per_mfo):.2f}]")
        print(f"Fitted parameters: μ={self.mu:.3f}, σ={self.sigma:.3f}, loc={loc:.3f}")

        # Perform KS test with correct parameters
        _, p_value = kstest(self.cost_per_mfo,
                            lambda x: lognorm.cdf(x, s=self.sigma, loc=loc, scale=np.exp(self.mu)))

        print(f"KS test p-value: {p_value}")

        # Visual check - you might want to add plotting code here
        # import matplotlib.pyplot as plt
        # plt.hist(self.cost_per_mfo, bins='auto', density=True, alpha=0.7)
        # x = np.linspace(min(self.cost_per_mfo), max(self.cost_per_mfo), 100)
        # plt.plot(x, lognorm.pdf(x, s=self.sigma, loc=loc, scale=np.exp(self.mu)))
        # plt.show()

        if p_value < 0.05:
            warnings.warn(f"Data may not follow a log-normal distribution (p-value: {p_value:.4e})")

        return self.mu, self.sigma

    def generate_random_samples(self, sample_size):
        """
            Generate n random samples from the current log-normal distribution

            Args:
                sample_size (int): Number of samples to generate

            Returns:
                np.ndarray: Array of random samples from log-normal distribution
            """
        # Generate random samples from log-normal distribution
        return np.random.lognormal(mean=self.mu, sigma=self.sigma, size=sample_size)


    def find_nearest_project(self, sampled_cost, available_indices):
        """
        Find the project with Cost Per MFO($/kW) nearest to the sampled Cost Per MFO($/kW) from available projects

        Args:
            sampled_cost (float): Sampled Cost Per MFO($/kW) to match
            available_indices (set): Set of available project indices

        Returns:
            int: Index of the nearest project, or None if no projects available
        """
        if not available_indices:
            return None

        # Calculate differences for available projects only
        available_indices_list = list(available_indices)
        available_costs = self.cost_per_mfo[available_indices_list]
        differences = np.abs(available_costs - sampled_cost)

        # Find the index with the minimum difference
        min_diff_idx = np.argmin(differences)
        nearest_bus_name_idx = available_indices_list[min_diff_idx]

        return nearest_bus_name_idx

    def random_sampling_from_distribution(self, sample_size):
        """
        Modified Step 5: Sample from distribution and select the nearest projects
        """
        available_indices = set(range(len(self.cost_per_mfo)))
        # Generate all random samples at once
        random_samples = self.generate_random_samples(sample_size)
        for i, sampled_cost in enumerate(random_samples):
            if len(available_indices) == 0:
                print("No more projects available for sampling")
                break
            # Find nearest available project
            nearest_idx = self.find_nearest_project(sampled_cost, available_indices)

            if nearest_idx is not None:
                # Add to selected projects
                project_info = {
                    'Bus Name': self.bus_names[nearest_idx],
                    'cost_per_mfo': self.cost_per_mfo[nearest_idx],
                    'sampled_cost': sampled_cost,
                    'sample_index': i + 1,
                    'difference': abs(self.cost_per_mfo[nearest_idx] - sampled_cost)
                }
                self.selected_projects_from_sample.append(project_info)
                # Remove from available projects
                available_indices.remove(nearest_idx)
                print(f"✓ Selected project {project_info['Bus Name']} with Derived Cost Per MFO($/kW) ${project_info['cost_per_mfo']:.3f}/kW (diff: ${project_info['difference']:.3f}) (sampled: ${project_info['sampled_cost']:.3f})")
            else:
                print("No available projects found")
                break

        # Create queue projects (remaining projects)
        remaining_indices = list(available_indices)
        for idx in remaining_indices:
            project_info = {
                'Bus Name': self.bus_names[idx],
                'cost_per_mfo': self.cost_per_mfo[idx]
            }
            self.exclude_projects.append(project_info)

        print(f"\nSampling complete! Selected {len(self.selected_projects_from_sample)} projects, {len(self.exclude_projects)} remaining in queue")

    def get_summary_statistics(self, toDesc):
        """
        Get summary statistics of the selected projects
        """
        df = pd.DataFrame(toDesc)
        return df.describe()

    def run_complete_workflow(self, sample_size):
        """
        Run the complete workflow with random sampling
        """
        self.load_and_process_data()
        self.fit_lognormal_distribution()
        self.random_sampling_from_distribution(sample_size)
        stats = self.get_summary_statistics(self.selected_projects_from_sample)
        print(f"\nSummary Statistics of Selected Projects: \n{stats}\n\n")
        rejected_stats = self.get_summary_statistics(self.exclude_projects)
        print(f"\nSummary Statistics of Rejected Projects: \n{rejected_stats}\n\n")
        print(f"MU {self.mu} Sigma {self.sigma}")

def main(sample_size,input_df):
    try:
        sampler = MFOCostSampler(input_df)
        sampler.run_complete_workflow(sample_size)
        exclude_projects_list = [proj['Bus Name'] for proj in sampler.exclude_projects]
        return exclude_projects_list
    except Exception as e:
        print(f"An error occurred: {e}")
        raise e
