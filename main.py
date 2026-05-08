"""
Neuromorphic Robot Simulation — Entry Point
Run:  python main.py
"""
from simulation import Simulation

if __name__ == "__main__":
    sim = Simulation(width=900, height=650)
    sim.run()