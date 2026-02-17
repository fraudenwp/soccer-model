import glob, os
import pandas as pd
cols = ["season_id", "fixture_id", "date", "home_id", "away_id", "home_goals", "away_goals"]
# Returns a dataframe that contains all of the directory's parquet files
def combine_directory_of_parquet(directory=r'C:\Users\mutu\Desktop\soccer\data\sportmonks\seasonal_processed\**.parquet', recursive=True, columns=[]):

    # Create an empty dataframe to hold our combined data
    merged_df = pd.DataFrame(columns=columns)

    # Iterate over all of the files in the provided directory and
    # configure if we want to recursively search the directory
    for filename in glob.iglob(pathname=directory, recursive=recursive):

        # Check if the file is actually a file (not a directory) and make sure it is a parquet file
        if os.path.isfile(filename):
            try:
                # Perform a read on our dataframe
                temp_df = pd.read_parquet(filename)

                # Attempt to merge it into our combined dataframe
                merged_df = pd.concat([merged_df, temp_df], ignore_index=True)

            except Exception as e:
                print('Skipping {} due to error: {}'.format(filename, e))
                continue;
        else:
            print('Not a file {}'.format(filename))

    # Return the result!
    return merged_df

df = combine_directory_of_parquet(columns=cols)
df.to_parquet("data/sportmonks/seasons_merged.parquet")
