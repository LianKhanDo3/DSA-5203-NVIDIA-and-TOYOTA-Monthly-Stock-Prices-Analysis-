clc; clear; close all;

%  Dataset 1 — NVIDIA Stock
% Load & resample to monthly
opts = detectImportOptions('NVIDIA_STOCK.csv');
opts.DataLines = 4; % skipping the 3 header rows
opts.VariableNames = {'Date','Adj_Close','Close','High','Low','Open','Volume'};
T1 = readtable('NVIDIA_STOCK.csv', opts);
T1.Date = datetime(T1.Date, 'InputFormat', 'yyyy-MM-dd');
T1 = sortrows(T1, 'Date');
 
% Resample to monthly average
T1.YearMonth = dateshift(T1.Date, 'start', 'month');
monthly_nvda = groupsummary(T1, 'YearMonth', 'mean', 'Adj_Close');
dates_nvda = monthly_nvda.YearMonth;
x_nvda = log(monthly_nvda.mean_Adj_Close);   
n1 = length(x_nvda);
 
% Seasonal component estimation (centered 12-month MA)
trend0_nvda = movmean(x_nvda, 12, 'Endpoints', 'discard');
pad1 = (n1 - length(trend0_nvda)) / 2;
trend0_nvda_full = [NaN(ceil(pad1),1); trend0_nvda; NaN(floor(pad1),1)];
detrended_nvda = x_nvda - trend0_nvda_full;

S_nvda = zeros(12,1);
for m = 1:12
    idx = m:12:n1;
    S_nvda(m) = mean(detrended_nvda(idx), 'omitnan');
end
S_nvda = S_nvda - mean(S_nvda);         
seasonal_nvda = repmat(S_nvda, ceil(n1/12), 1);
seasonal_nvda = seasonal_nvda(1:n1);

% for part (b) y_t: removing seasonality 
y_nvda = x_nvda - seasonal_nvda;

% for part (c) z_t: removeing the trend from y_t 
trend_y_nvda = movmean(y_nvda, 12, 'Endpoints', 'discard');
pad1b = (n1 - length(trend_y_nvda)) / 2;
trend_y_nvda_full = [NaN(ceil(pad1b),1); trend_y_nvda; NaN(floor(pad1b),1)];
z_nvda = y_nvda - trend_y_nvda_full;
z_nvda_clean = z_nvda(~isnan(z_nvda));

% (a) Plot original x_t 
figure;
plot(dates_nvda, x_nvda, 'b', 'LineWidth', 1.2);
title('NVIDIA – (a) Original Series x_t (log Monthly Average)');
xlabel('Year'); ylabel('ln(Adj. Close)');
grid on;

% (b) Plot y_t after removing seasonality 
figure;
plot(dates_nvda, y_nvda, 'r', 'LineWidth', 1.2);
title('NVIDIA – (b) y_t = x_t - S_t  (Seasonality Removed)');
xlabel('Year'); ylabel('y_t');
grid on;

% (c) Plot z_t after removing trend 
figure;
plot(dates_nvda, z_nvda, 'Color', [0.85 0.65 0.0], 'LineWidth', 1.1);
yline(0, '--k');
title('NVIDIA – (c) z_t = y_t - T_t  (Trend Removed / Residual)');
xlabel('Year'); ylabel('z_t');
grid on;

% (d) ACF of z_t 
figure;
autocorr(z_nvda_clean, 'NumLags', 40);
title('NVIDIA – (d) ACF of z_t');


%  Dataset 2 — Toyota Stock

% Resampling to monthly
T2 = readtable('Toyota_Stock_1980_2025.csv', 'TextType', 'string');
T2.Date = datetime(T2.Date, 'InputFormat', 'yyyy-MM-dd');
T2 = sortrows(T2, 'Date');

T2.YearMonth = dateshift(T2.Date, 'start', 'month');
monthly_toy = groupsummary(T2, 'YearMonth', 'mean', 'Adj_Close');
dates_toy = monthly_toy.YearMonth;
x_toy = log(monthly_toy.mean_Adj_Close);
n2 = length(x_toy);

% Seasonal component estimation
trend0_toy = movmean(x_toy, 12, 'Endpoints', 'discard');
pad2 = (n2 - length(trend0_toy)) / 2;
trend0_toy_full = [NaN(ceil(pad2),1); trend0_toy; NaN(floor(pad2),1)];
detrended_toy = x_toy - trend0_toy_full;

S_toy = zeros(12,1);
for m = 1:12
    idx = m:12:n2;
    S_toy(m) = mean(detrended_toy(idx), 'omitnan');
end
S_toy = S_toy - mean(S_toy);
seasonal_toy = repmat(S_toy, ceil(n2/12), 1);
seasonal_toy = seasonal_toy(1:n2);

% for part (b) y_t: removing seasonality 
y_toy = x_toy - seasonal_toy;

% for part (c) z_t: removeing the trend from y_t 
trend_y_toy = movmean(y_toy, 12, 'Endpoints', 'discard');
pad2b = (n2 - length(trend_y_toy)) / 2;
trend_y_toy_full = [NaN(ceil(pad2b),1); trend_y_toy; NaN(floor(pad2b),1)];
z_toy = y_toy - trend_y_toy_full;
z_toy_clean = z_toy(~isnan(z_toy));

% (a) Plot original x_t 
figure;
plot(dates_toy, x_toy, 'b', 'LineWidth', 1.2);
title('Toyota – (a) Original Series x_t (log Monthly Average)');
xlabel('Year'); ylabel('ln(Adj. Close)');
grid on;

% (b) Plot y_t after removing seasonality 
figure;
plot(dates_toy, y_toy, 'r', 'LineWidth', 1.2);
title('Toyota – (b) y_t = x_t - S_t  (Seasonality Removed)');
xlabel('Year'); ylabel('y_t');
grid on;

% (c) Plot z_t after removing trend 
figure;
plot(dates_toy, z_toy, 'Color', [0.85 0.65 0.0], 'LineWidth', 1.1);
yline(0, '--k');
title('Toyota – (c) z_t = y_t - T_t  (Trend Removed / Residual)');
xlabel('Year'); ylabel('z_t');
grid on;

% (d) ACF of z_t 
figure;
autocorr(z_toy_clean, 'NumLags', 40);
title('Toyota – (d) ACF of z_t');

%  Part (b) & (c): ACF for AR(2) — y_t = 0.6*y_{t-1} + 0.3*y_{t-2} + e_t
% Using Yule-Walker equaetion

phi1 = 0.6; 
phi2 = 0.3;
nLags = 20; 

% initial conditions
rho = zeros(nLags+1, 1);
rho(1) = 1; 
rho(2) = phi1 / (1 - phi2);                   
rho(3) = phi1*rho(2) + phi2*rho(1); 

% Recursion: rho(j) = phi1*rho(j-1) + phi2*rho(j-2) for j >= 3
for j = 4:nLags+1
    rho(j) = phi1*rho(j-1) + phi2*rho(j-2);
end

% Print first few values
fprintf('AR(2) ACF values:\n');
for j = 1:6
    fprintf('  rho(%d) = %.4f\n', j-1, rho(j));
end

% (c) Plot ACF
figure;
stem(0:nLags, rho, 'b', 'filled', 'LineWidth', 1.3);
hold on;
conf = 1.96 / sqrt(500); % 95% bounds (assuming N=500)
yline( conf, '--r', 'LineWidth', 1);
yline(-conf, '--r', 'LineWidth', 1);
yline(0, 'k', 'LineWidth', 0.8);
hold off;
title('Part(c): ACF of AR(2) — y_t = 0.6y_{t-1} + 0.3y_{t-2} + epsilon_t');
xlabel('Lag j'); ylabel('rho_j');
grid on;
