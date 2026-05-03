import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

class Plotter:

    def VisualizerWithIndeces(self, pcd, keypoint_indices):
        keypoints = pcd.select_by_index(keypoint_indices)

        pcd.paint_uniform_color([0.7, 0.7, 0.7])
        keypoints.paint_uniform_color([1, 0, 0])

        o3d.visualization.draw_geometries([pcd, keypoints])
        o3d.visualization.draw_geometries([keypoints])

    def VisualizerWithoutIndeces(self, pcd, keypoints):
        pcd.paint_uniform_color([0.7, 0.7, 0.7])
        keypoints.paint_uniform_color([1, 0, 0])

        o3d.visualization.draw_geometries([pcd, keypoints])
        o3d.visualization.draw_geometries([keypoints])

    def plot_gamma_distance_scatter(self, title, g21, g32, Z):
        X, Y = np.meshgrid(g21, g32)

        # 🔥 flatten
        Xf = X.flatten()
        Yf = Y.flatten()
        Zf = Z.T.flatten()

        # NaN szűrés
        mask = ~np.isnan(Zf)

        Xf = Xf[mask]
        Yf = Yf[mask]
        Zf = Zf[mask]

        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")

        sc = ax.scatter(
            Xf,
            Yf,
            Zf,
            c=Zf,
            cmap="viridis",
            s=20
        )

        ax.set_xlabel(r"$\gamma_{21}$")
        ax.set_ylabel(r"$\gamma_{32}$")
        ax.set_zlabel("Error")

        fig.colorbar(sc, label="Error")

        ax.set_title(title)

        plt.tight_layout()
        plt.show()

    def plot_surface(self, title, g21, g32, Z):
        X, Y = np.meshgrid(g21, g32)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        ax.plot_surface(X, Y, Z.T, cmap='viridis')

        ax.set_xlabel("gamma_21")
        ax.set_ylabel("gamma_32")
        ax.set_zlabel("error")

        ax.set_title(title)

        plt.tight_layout()

        plt.show()

    def plot_heatmap(self, title, g21, g32, Z):
        # Meshgrid
        X, Y = np.meshgrid(g21, g32)

        # Minimum keresése (nan-ek kihagyása)
        Z_masked = np.ma.masked_invalid(Z)
        min_idx = np.unravel_index(np.argmin(Z_masked), Z.shape)

        min_g21 = g21[min_idx[0]]
        min_g32 = g32[min_idx[1]]
        min_val = Z[min_idx]

        print(f"\nMinimum:")
        print(f"gamma_21 = {min_g21:.4f}")
        print(f"gamma_32 = {min_g32:.4f}")
        print(f"error    = {min_val:.6f}")

        plt.figure(figsize=(8, 6))

        im = plt.imshow(
            Z.T,
            origin='lower',
            extent=[g21.min(), g21.max(), g32.min(), g32.max()],
            aspect='auto',
            cmap='viridis'
        )

        # kontúrok
        levels = np.linspace(np.nanmin(Z), np.nanmax(Z), 10)
        plt.contour(X, Y, Z.T, levels=levels, colors='white', linewidths=0.5, alpha=0.7)

        plt.scatter(min_g21, min_g32,
                    color='red',
                    s=80,
                    edgecolors='black',
                    label='Minimum')

        plt.text(min_g21, min_g32,
                 f"\n({min_g21:.3f}, {min_g32:.3f})",
                 color='white',
                 fontsize=9,
                 ha='left',
                 va='bottom')

        cbar = plt.colorbar(im)
        cbar.set_label("Registration error", rotation=270, labelpad=15)

        plt.xlabel(r'$\gamma_{21}$', fontsize=12)
        plt.ylabel(r'$\gamma_{32}$', fontsize=12)

        plt.title(title, fontsize=14)

        plt.legend()
        plt.tight_layout()

        plt.show()
