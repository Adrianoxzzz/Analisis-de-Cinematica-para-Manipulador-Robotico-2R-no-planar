l1 = 16.5; % length of first arm
l2 = 5; % distance between joints
l3 = 9; % distance of second arm

k1 = 0:0.1:pi/2; % all possible theta1 values
k2 = 0:0.1:pi/2; % all possible theta2 values

[K1,K2] = meshgrid(k1, k2); % generate a grid of theta1 and theta2 values

X = l3 * cos(K1).*cos(K2) - l2 * sin(K1); % compute x coordinates
Y = l2 * cos(K1) + l3 * cos(K2).* sin(K1); % compute y coordinates
Z = l1 + l3 * sin(K2); % compute z coordinates

data1 = [X(:) Y(:) Z(:) K1(:)]; % create x-y-z-theta1 dataset
data2 = [X(:) Y(:) Z(:) K2(:)]; % create x-y-z-theta2 dataset

scatter3(X(:), Y(:), Z(:), 'r.'); % use scatter3 instead of plot for 3D scatter plot
axis equal;
xlabel('X','fontsize',10);
ylabel('Y','fontsize',10);
zlabel('Z','fontsize',10);
title('X-Y-Z co-ordinates generated for all theta1 and theta2 combinations using forward kinematics formula','fontsize',10);
zlim([0 max(Z(:))])

% Export data1 and data2 to CSV files
csvwrite('data1_1.csv', data1); % Export data1 to data1.csv
csvwrite('data2_1.csv', data2); % Export data2 to data2.csv

disp('Data1 and Data2 have been successfully exported to data1.csv and data2.csv');